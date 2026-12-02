package engine

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"io"
)

const (
	ngnn7L1         = 8
	ngnn7L2         = 32
	ngnn7InputShift = 9
	ngnn7HeadShift  = 7
	ngnn7BiasLimit  = 1 << 23
	ngnn7HeadScale  = 1 << (2 * ngnn7HeadShift)
	ngnn7Block      = 32
)

type ngnn7Head struct {
	// Each group of 32 inputs stores its eight L1 weight segments together.
	l1         []int8
	l1Bias     [ngnn7L1]int32
	l2         [ngnn7L2 * ngnn7L1]int8
	l2Bias     [ngnn7L2]int32
	output     [ngnn7L2]int8
	outputBias int32
}

func readNGNN7(r io.Reader, prefix []byte) (*NGNN1Network, error) {
	var header [112]byte
	copy(header[:], prefix)
	if _, err := io.ReadFull(r, header[len(prefix):]); err != nil {
		return nil, fmt.Errorf("NGNN7 header: %w", err)
	}
	u32 := func(offset int) uint32 { return binary.LittleEndian.Uint32(header[offset:]) }
	h, kb, nb := int(u32(8)), int(u32(12)), int(u32(16))
	if u32(4) != 7 {
		return nil, fmt.Errorf("NGNN7: invalid version %d", u32(4))
	}
	if h < 16 || h > ngnn1MaxHidden || h%16 != 0 {
		return nil, fmt.Errorf("NGNN7: invalid hidden size %d", h)
	}
	if kb < 1 || kb > 8 || (nb != 1 && nb != 2 && nb != 4 && nb != 8) {
		return nil, fmt.Errorf("NGNN7: invalid king/output bucket counts %d/%d", kb, nb)
	}
	if u32(20) != ngnn1QA || u32(24) != 1<<ngnn7HeadShift || u32(28) != ngnn1Scale {
		return nil, fmt.Errorf("NGNN7: invalid quantization constants")
	}
	if u32(96) != ngnn7L1 || u32(100) != ngnn7L2 || u32(104) != ngnn7InputShift || u32(108) != ngnn7HeadShift {
		return nil, fmt.Errorf("NGNN7: invalid head widths or shifts")
	}
	n := &NGNN1Network{hidden: h, version: 7, kingBuckets: kb, buckets: nb}
	copy(n.kingMap[:], header[32:96])
	if !n.validKingLayout() {
		return nil, fmt.Errorf("NGNN7: king bucket map entry out of range")
	}

	transformerSize := (kb*ngnn1Features + 1) * h * 2
	headSize := 2*h*ngnn7L1 + ngnn7L1*ngnn7L2 + ngnn7L2 + 4*(ngnn7L1+ngnn7L2+1)
	data := make([]byte, transformerSize+nb*headSize+4)
	if _, err := io.ReadFull(r, data); err != nil {
		return nil, fmt.Errorf("NGNN7 payload: %w", err)
	}
	var extra [1]byte
	if count, err := io.ReadFull(r, extra[:]); count != 0 || err != io.EOF {
		return nil, fmt.Errorf("NGNN7: trailing data or read error: %v", err)
	}
	payload := data[:len(data)-4]
	crc := crc32.Update(crc32.ChecksumIEEE(header[:]), crc32.IEEETable, payload)
	if crc != binary.LittleEndian.Uint32(data[len(payload):]) {
		return nil, fmt.Errorf("NGNN7: CRC mismatch")
	}

	transformer := make([]int16, transformerSize/2)
	for i := range transformer {
		transformer[i] = int16(binary.LittleEndian.Uint16(payload[2*i:]))
	}
	n.weights, n.bias = transformer[:len(transformer)-h], transformer[len(transformer)-h:]
	n.head7 = make([]ngnn7Head, nb)
	for i := range n.head7 {
		start := transformerSize + i*headSize
		if !n.head7[i].decode(payload[start:start+headSize], 2*h) {
			return nil, fmt.Errorf("NGNN7: head bias out of range in output bucket %d", i)
		}
	}
	n.compactInput = n.compactInputBound()
	return n, nil
}

func (head *ngnn7Head) decode(data []byte, width int) bool {
	head.l1 = make([]int8, ngnn7L1*width)
	for row := 0; row < ngnn7L1; row++ {
		for input := 0; input < width; input++ {
			block, lane := input/ngnn7Block, input%ngnn7Block
			head.l1[(block*ngnn7L1+row)*ngnn7Block+lane] = int8(data[row*width+input])
		}
	}
	data = data[len(head.l1):]
	readBias := func(dst []int32) bool {
		for i := range dst {
			dst[i] = int32(binary.LittleEndian.Uint32(data))
			data = data[4:]
			if dst[i] < -ngnn7BiasLimit || dst[i] > ngnn7BiasLimit {
				return false
			}
		}
		return true
	}
	if !readBias(head.l1Bias[:]) {
		return false
	}
	for i := range head.l2 {
		head.l2[i] = int8(data[i])
	}
	data = data[len(head.l2):]
	if !readBias(head.l2Bias[:]) {
		return false
	}
	for i := range head.output {
		head.output[i] = int8(data[i])
	}
	data = data[len(head.output):]
	head.outputBias = int32(binary.LittleEndian.Uint32(data))
	return head.outputBias >= -ngnn7BiasLimit && head.outputBias <= ngnn7BiasLimit
}

func ngnn7ActivateGo[T int16 | int32](dst []byte, accum []T) {
	for i, value := range accum {
		x := min(ngnn1QA, max(0, int(value)))
		dst[i] = byte(x * x >> ngnn7InputShift)
	}
}

func ngnn7Clip(sum int32) byte {
	return byte(min(127, max(0, sum>>ngnn7HeadShift)))
}

func ngnn7Score(sum int32) int {
	cp := int64(sum) * ngnn1Scale / ngnn7HeadScale
	return int(min(ngnn1ScoreLimit, max(-ngnn1ScoreLimit, cp)))
}

func (head *ngnn7Head) evaluateWide(us, them []int32) int {
	var inputs [2 * ngnn1MaxHidden]byte
	h := len(us)
	ngnn7ActivateGo(inputs[:h], us)
	ngnn7ActivateGo(inputs[h:2*h], them)
	if ngnn7HasAVX2 {
		return head.evaluateAVX2(inputs[:2*h])
	}
	return head.evaluateGo(inputs[:2*h])
}

func (head *ngnn7Head) evaluateGo(inputs []byte) int {
	l1 := head.l1Bias
	for block := 0; block < len(inputs)/ngnn7Block; block++ {
		start := block * ngnn7Block
		x := inputs[start : start+ngnn7Block]
		for row := range l1 {
			offset := (block*ngnn7L1 + row) * ngnn7Block
			for i, w := range head.l1[offset : offset+ngnn7Block] {
				l1[row] += int32(x[i]) * int32(w)
			}
		}
	}
	var a1 [ngnn7L1]byte
	for i, sum := range l1 {
		a1[i] = ngnn7Clip(sum)
	}
	output := head.outputBias
	for row, bias := range head.l2Bias {
		sum := bias
		for i, x := range a1 {
			sum += int32(x) * int32(head.l2[row*ngnn7L1+i])
		}
		output += int32(ngnn7Clip(sum)) * int32(head.output[row])
	}
	return ngnn7Score(output)
}

func ngnn7EvaluateCompactGo(head *ngnn7Head, us, them []int16) int {
	var inputs [2 * ngnn1MaxHidden]byte
	h := len(us)
	ngnn7ActivateGo(inputs[:h], us)
	ngnn7ActivateGo(inputs[h:2*h], them)
	return head.evaluateGo(inputs[:2*h])
}
