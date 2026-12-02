package engine

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"slices"
)

const (
	pairedEncoding        = "ngn-paired-v1"
	pairedVersion         = 1
	pairedAlignment       = 32
	pairedBuckets         = 8
	pairedTransformerClip = 254
	pairedProductDivisor  = 512
	pairedInputMax        = pairedTransformerClip * pairedTransformerClip / pairedProductDivisor
	pairedHiddenShift     = 6
	pairedHiddenClip      = 127
	pairedOutputDivisor   = 16
	pairedOutputScale     = 0.25
	pairedScoreDivisor    = pairedOutputDivisor / pairedOutputScale
	pairedHeaderSize      = 4 + 4*4 + 64
)

const (
	pairedAffine = 1 + iota
	pairedStack
)

type pairedLayer struct {
	bias   []int32
	weight []int8 // Output-major rows with the NGP1 zero padding.
	stride int
}

type pairedHead struct {
	buckets [pairedBuckets][]pairedLayer
}

func (s EvalSpec) pairedHeadKind() (uint32, error) {
	layoutOK := len(s.Widths) > 0 && s.Widths[0] >= 16 && s.Widths[0] <= ngnn1MaxHidden && s.Widths[0]%16 == 0
	if s.Version != pairedVersion || s.Family != "sf17-layer-stack" || s.Encoding != pairedEncoding ||
		s.Features != "relative-768" || !layoutOK || s.PSQTBuckets != 0 || s.Stacks != pairedBuckets ||
		s.StackRule != "ngn-piece-count" || s.OutputScale != pairedOutputScale ||
		!slices.Equal(s.Quantization, []int{1, pairedTransformerClip, pairedProductDivisor, pairedHiddenShift,
			pairedHiddenClip, pairedOutputDivisor, 0}) {
		return 0, fmt.Errorf("EvalSpec: invalid NGP1 architecture")
	}
	if len(s.KingBucketMap) != 64 || s.KingBuckets < 1 || s.KingBuckets > 8 ||
		int(slices.Max(s.KingBucketMap))+1 != s.KingBuckets {
		return 0, fmt.Errorf("EvalSpec: invalid NGP1 king bucket map")
	}
	switch {
	case slices.Equal(s.Widths[1:], []int{1}) && slices.Equal(s.Activations, []string{"pairwise"}):
		return pairedAffine, nil
	case slices.Equal(s.Widths[1:], []int{16, 32, 1}) && slices.Equal(s.Activations, []string{"pairwise", "crelu", "crelu"}):
		return pairedStack, nil
	default:
		return 0, fmt.Errorf("EvalSpec: invalid NGP1 head layout")
	}
}

func pairedStride(inputs int) int {
	return (inputs + pairedAlignment - 1) &^ (pairedAlignment - 1)
}

func loadPairedWeights(s EvalSpec, path string) (*NGNN1Network, error) {
	kind, err := s.pairedHeadKind()
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("NGP1: %w", err)
	}
	defer f.Close()
	var header [pairedHeaderSize]byte
	if _, err := io.ReadFull(f, header[:]); err != nil {
		return nil, fmt.Errorf("NGP1 header: %w", err)
	}
	le := binary.LittleEndian
	if string(header[:4]) != "NGP1" || le.Uint32(header[4:8]) != pairedVersion {
		return nil, fmt.Errorf("NGP1: unsupported magic or version")
	}
	width := s.Widths[0]
	if le.Uint32(header[8:12]) != uint32(width) || le.Uint32(header[12:16]) != uint32(s.KingBuckets) ||
		le.Uint32(header[16:20]) != kind || !slices.Equal(header[20:], s.KingBucketMap) {
		return nil, fmt.Errorf("NGP1: descriptor and weight header disagree")
	}

	words := (s.KingBuckets*ngnn1Features + 1) * width
	size := 2*words + 4 // Transformer plus trailing CRC.
	for i, outputs := range s.Widths[1:] {
		size += pairedBuckets * outputs * (4 + pairedStride(s.Widths[i]))
	}
	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("NGP1: %w", err)
	}
	if want := int64(pairedHeaderSize + size); info.Size() != want {
		return nil, fmt.Errorf("NGP1: weight length %d, expected %d", info.Size(), want)
	}
	data := make([]byte, size)
	if _, err := io.ReadFull(f, data); err != nil {
		return nil, fmt.Errorf("NGP1 weights: %w", err)
	}
	var extra [1]byte
	if _, err := io.ReadFull(f, extra[:]); err != io.EOF {
		return nil, fmt.Errorf("NGP1: trailing data or read error: %v", err)
	}
	payload := data[:size-4]
	crc := crc32.Update(crc32.ChecksumIEEE(header[:]), crc32.IEEETable, payload)
	if crc != le.Uint32(data[size-4:]) {
		return nil, fmt.Errorf("NGP1: CRC mismatch")
	}

	transformer := make([]int16, words)
	for i := range transformer {
		transformer[i] = int16(le.Uint16(payload[i*2:]))
	}
	// Even a diagnostic board filling all 64 squares plus the bias uses
	// at most 65 signed int16 terms, which always fit in int32.
	net := &NGNN1Network{
		hidden: width, buckets: pairedBuckets, kingBuckets: s.KingBuckets,
		bias: transformer[:width:width], weights: transformer[width:], paired: new(pairedHead),
	}
	copy(net.kingMap[:], s.KingBucketMap)
	payload = payload[2*words:]
	for b := range net.paired.buckets {
		stack := make([]pairedLayer, len(s.Widths)-1)
		for i, outputs := range s.Widths[1:] {
			inputs := s.Widths[i]
			layer := &stack[i]
			layer.stride = pairedStride(inputs)
			layer.bias = make([]int32, outputs)
			layer.weight = make([]int8, outputs*layer.stride)
			for out := range layer.bias {
				layer.bias[out] = int32(le.Uint32(payload[out*4:]))
			}
			payload = payload[4*outputs:]
			maxInput := int64(pairedHiddenClip)
			if i == 0 {
				maxInput = pairedInputMax
			}
			for out, bias := range layer.bias {
				row := layer.weight[out*layer.stride : (out+1)*layer.stride]
				low, high := int64(bias), int64(bias)
				for in := range row {
					w := int8(payload[in])
					row[in] = w
					if in >= inputs && w != 0 {
						return nil, fmt.Errorf("NGP1: nonzero padding at stack %d layer %d row %d", b, i, out)
					}
					low += int64(min(0, w)) * maxInput
					high += int64(max(0, w)) * maxInput
				}
				// Bound every signed partial sum, even if terms can cancel.
				if low < math.MinInt32 || high > math.MaxInt32 {
					return nil, fmt.Errorf("NGP1: int32 affine overflow at stack %d layer %d row %d", b, i, out)
				}
				payload = payload[layer.stride:]
			}
		}
		net.paired.buckets[b] = stack
	}
	net.compactInput = net.compactInputBound()
	return net, nil
}

func (h *pairedHead) evaluate(us, them []int32, bucket int) int {
	var input [ngnn1MaxHidden]byte
	half := len(us) / 2
	pairedActivate(input[:half], us[:half], us[half:])
	pairedActivate(input[half:2*half], them[:half], them[half:])
	return h.evaluateHead(input[:], bucket)
}

func (h *pairedHead) evaluateCompact(us, them []int16, bucket int) int {
	var input [ngnn1MaxHidden]byte
	half := len(us) / 2
	pairedActivateCompact(input[:half], us[:half], us[half:])
	pairedActivateCompact(input[half:2*half], them[:half], them[half:])
	return h.evaluateHead(input[:], bucket)
}

func (h *pairedHead) evaluateHead(values []byte, bucket int) int {
	stack := h.buckets[bucket]
	var hidden [2][pairedAlignment]byte
	for i, layer := range stack[:len(stack)-1] {
		for out := range layer.bias {
			sum := layer.affine(values, out)
			hidden[i][out] = byte(min(pairedHiddenClip, max(0, sum>>pairedHiddenShift)))
		}
		values = hidden[i][:]
	}
	score := int(stack[len(stack)-1].affine(values, 0)) / pairedScoreDivisor
	return min(ngnn1ScoreLimit, max(-ngnn1ScoreLimit, score))
}

func (layer pairedLayer) affine(input []byte, out int) int32 {
	weight := layer.weight[out*layer.stride : (out+1)*layer.stride]
	return layer.bias[out] + pairedDot(input[:layer.stride], weight)
}

func pairedActivateGo(dst []byte, first, second []int32) {
	for i := range dst {
		a := min(pairedTransformerClip, max(0, first[i]))
		b := min(pairedTransformerClip, max(0, second[i]))
		dst[i] = byte(a * b / pairedProductDivisor)
	}
}

func pairedActivateCompactGo(dst []byte, first, second []int16) {
	for i := range dst {
		a := int(min(pairedTransformerClip, max(0, first[i])))
		b := int(min(pairedTransformerClip, max(0, second[i])))
		dst[i] = byte(a * b / pairedProductDivisor)
	}
}

func pairedDotGo(input []byte, weight []int8) int32 {
	var sum int32
	for i, x := range input {
		sum += int32(x) * int32(weight[i])
	}
	return sum
}
