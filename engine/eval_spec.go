package engine

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
)

// EvalSpec describes a supported evaluation architecture and its weight encoding.
type EvalSpec struct {
	Version       int      `json:"version"`
	Family        string   `json:"family"`
	Features      string   `json:"features"`
	KingBuckets   int      `json:"king_buckets"`
	KingBucketMap []uint8  `json:"king_bucket_map"`
	Widths        []int    `json:"widths"`
	Activations   []string `json:"activations"`
	PSQTBuckets   int      `json:"psqt_buckets"`
	Stacks        int      `json:"stacks"`
	StackRule     string   `json:"stack_rule"`
	Quantization  []int    `json:"quantization"`
	Encoding      string   `json:"encoding"`
	OutputScale   float64  `json:"output_scale"`
}

type describedNet struct {
	ngn  *NGNN1Network
	sf17 *sf17Network
}

const evalSpecMaxBytes = 64 << 10

func loadEvalSpec(path string) (EvalSpec, error) {
	var spec EvalSpec
	f, err := os.Open(path)
	if err != nil {
		return spec, err
	}
	defer f.Close()
	limited := &io.LimitedReader{R: f, N: evalSpecMaxBytes + 1}
	var descriptor bytes.Buffer
	decoder := json.NewDecoder(io.TeeReader(limited, &descriptor))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&spec); err != nil {
		return spec, fmt.Errorf("EvalSpec: %w", err)
	}
	err = decoder.Decode(new(any))
	if limited.N == 0 {
		return spec, fmt.Errorf("EvalSpec: descriptor exceeds %d bytes", evalSpecMaxBytes)
	}
	if err != io.EOF {
		return spec, fmt.Errorf("EvalSpec: expected exactly one JSON object")
	}
	if spec.Version != 1 {
		return spec, fmt.Errorf("EvalSpec: unsupported version %d", spec.Version)
	}
	switch spec.Family {
	case "ngn-single":
		err = spec.validateNGN()
	case "sf17-layer-stack":
		if spec.Encoding == pairedEncoding {
			return decodePairedEvalSpec(descriptor.Bytes())
		}
		err = validateSF17Spec(spec)
	default:
		err = fmt.Errorf("EvalSpec: unsupported family %q", spec.Family)
	}
	return spec, err
}

// A paired king map must be an array of integers. The legacy byte slice
// also accepts base64 strings.
type pairedEvalSpec struct {
	EvalSpec
	KingBucketMap []int `json:"king_bucket_map"`
}

func decodePairedEvalSpec(data []byte) (EvalSpec, error) {
	scanner := json.NewDecoder(bytes.NewReader(data))
	scanner.UseNumber()
	keys, err := scanPairedDescriptorValue(scanner)
	if err != nil {
		return EvalSpec{}, fmt.Errorf("EvalSpec: NGP1 descriptor: %w", err)
	}
	var wire pairedEvalSpec
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&wire); err != nil {
		return EvalSpec{}, fmt.Errorf("EvalSpec: NGP1 descriptor: %w", err)
	}
	required := [...]string{
		"version", "family", "features", "king_buckets", "king_bucket_map",
		"widths", "activations", "psqt_buckets", "stacks", "stack_rule",
		"quantization", "encoding", "output_scale",
	}
	for _, key := range required {
		if _, ok := keys[key]; !ok {
			return EvalSpec{}, fmt.Errorf("EvalSpec: NGP1 descriptor requires %q", key)
		}
	}
	if len(keys) != len(required) {
		return EvalSpec{}, fmt.Errorf("EvalSpec: NGP1 descriptor contains an unexpected key")
	}
	spec := wire.EvalSpec
	spec.KingBucketMap = make([]uint8, len(wire.KingBucketMap))
	for i, bucket := range wire.KingBucketMap {
		if bucket < 0 || bucket >= pairedBuckets {
			return EvalSpec{}, fmt.Errorf("EvalSpec: NGP1 king bucket map entry %d out of range", i)
		}
		spec.KingBucketMap[i] = uint8(bucket)
	}
	_, err = spec.pairedHeadKind()
	return spec, err
}

// The NGP1 descriptor has no nullable fields or array entries.
func scanPairedDescriptorValue(decoder *json.Decoder) (map[string]struct{}, error) {
	token, err := decoder.Token()
	if err != nil {
		return nil, err
	}
	var keys map[string]struct{}
	switch token {
	case nil:
		return nil, fmt.Errorf("null is not allowed")
	case json.Delim('{'):
		keys = make(map[string]struct{})
		for decoder.More() {
			token, err := decoder.Token()
			if err != nil {
				return nil, err
			}
			key := token.(string) // Decoder.Token returns a string for an object key.
			if _, exists := keys[key]; exists {
				return nil, fmt.Errorf("duplicate key %q", key)
			}
			keys[key] = struct{}{}
			if _, err := scanPairedDescriptorValue(decoder); err != nil {
				return nil, err
			}
		}
	case json.Delim('['):
		for decoder.More() {
			if _, err := scanPairedDescriptorValue(decoder); err != nil {
				return nil, err
			}
		}
	default:
		return nil, nil
	}
	_, err = decoder.Token()
	return keys, err
}

func (s EvalSpec) validateNGN() error {
	if s.Features != "relative-768" || len(s.Widths) != 1 || s.Widths[0] < 1 || s.Widths[0] > ngnn1MaxHidden ||
		len(s.Activations) != 1 || (s.Activations[0] != "crelu" && s.Activations[0] != "screlu") ||
		s.PSQTBuckets != 0 || s.StackRule != "ngn-piece-count" || s.Stacks < 1 || s.Stacks > 8 ||
		len(s.Quantization) != 2 || s.Quantization[0] < 1 || s.Quantization[0] > 32767 ||
		s.Quantization[1] < 1 || s.Quantization[1] > 32767 || s.OutputScale <= 0 || s.OutputScale > 10000 {
		return fmt.Errorf("EvalSpec: invalid ngn-single architecture")
	}
	if s.KingBuckets < 0 || s.KingBuckets > 64 || (s.KingBuckets == 0 && len(s.KingBucketMap) != 0) ||
		(s.KingBuckets != 0 && len(s.KingBucketMap) != 64) {
		return fmt.Errorf("EvalSpec: invalid ngn king bucket map")
	}
	for _, bucket := range s.KingBucketMap {
		if int(bucket) >= s.KingBuckets {
			return fmt.Errorf("EvalSpec: ngn king bucket map entry out of range")
		}
	}
	switch s.Encoding {
	case "ngn-native":
		if s.Activations[0] != "screlu" || !slices.Equal(s.Quantization, []int{ngnn1QA, ngnn1QB}) ||
			s.OutputScale != ngnn1Scale {
			return fmt.Errorf("EvalSpec: ngn-native requires its header quantization and SCReLU")
		}
	case "ngn-i16le":
	default:
		return fmt.Errorf("EvalSpec: unsupported ngn weight encoding %q", s.Encoding)
	}
	return nil
}

func (s EvalSpec) loadWeights(path string) (describedNet, error) {
	if s.Family == "sf17-layer-stack" {
		if s.Encoding == pairedEncoding {
			net, err := loadPairedWeights(s, path)
			return describedNet{ngn: net}, err
		}
		net, err := loadSF17Weights(s, path)
		return describedNet{sf17: net}, err
	}
	if s.Encoding == "ngn-i16le" {
		net, err := s.loadNGNWeights(path)
		return describedNet{ngn: net}, err
	}
	n, err := LoadNGNN1(path)
	if err != nil {
		return describedNet{}, err
	}
	if n.version < 1 || n.version > 3 || n.hidden != s.Widths[0] || n.bucketCount() != s.Stacks ||
		(n.kingInputs() && (n.kingBuckets != s.KingBuckets || !slices.Equal(n.kingMap[:], s.KingBucketMap))) ||
		(!n.kingInputs() && s.KingBuckets != 0) {
		return describedNet{}, fmt.Errorf("EvalSpec: descriptor and ngn-native weight header disagree")
	}
	return describedNet{ngn: n}, nil
}

type ngnSpecOutput struct {
	squared bool
	qa, qb  int64
	scale   float64
}

func (s EvalSpec) loadNGNWeights(path string) (*NGNN1Network, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	width := s.Widths[0]
	n := &NGNN1Network{
		// The existing accumulator kernels use 16-lane blocks. Zero padding
		// keeps those kernels compatible with every descriptor width.
		hidden:      (width + 15) &^ 15,
		buckets:     s.Stacks,
		kingBuckets: s.KingBuckets,
		specOutput:  &ngnSpecOutput{s.Activations[0] == "screlu", int64(s.Quantization[0]), int64(s.Quantization[1]), s.OutputScale},
	}
	copy(n.kingMap[:], s.KingBucketMap)
	size := int64(2*(n.featureCount()+1+2*n.buckets)*width + 4*n.buckets)
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if info.Size() != size {
		return nil, fmt.Errorf("EvalSpec: ngn weight length %d, expected %d", info.Size(), size)
	}
	buf := make([]byte, width*2)
	readRows := func(rows int) ([]int16, error) {
		out := make([]int16, rows*n.hidden)
		for i := 0; i < rows; i++ {
			if _, err := io.ReadFull(f, buf); err != nil {
				return nil, err
			}
			for j := 0; j < width; j++ {
				out[i*n.hidden+j] = int16(binary.LittleEndian.Uint16(buf[2*j:]))
			}
		}
		return out, nil
	}
	if n.weights, err = readRows(n.featureCount()); err != nil {
		return nil, err
	}
	if n.bias, err = readRows(1); err != nil {
		return nil, err
	}
	if n.output, err = readRows(2 * n.buckets); err != nil {
		return nil, err
	}
	biases := make([]int32, n.buckets)
	if err := binary.Read(f, binary.LittleEndian, biases); err != nil {
		return nil, err
	}
	var extra [1]byte
	if _, err := io.ReadFull(f, extra[:]); err != io.EOF {
		return nil, fmt.Errorf("EvalSpec: trailing ngn weight data")
	}
	n.outputBias, n.otherBiases = biases[0], biases[1:]
	return n, nil
}

func (q *ngnSpecOutput) evaluate(us, them []int32, weights []int16, bias int32) int {
	var sum int64
	for i := range us {
		a, b := min(q.qa, max(0, int64(us[i]))), min(q.qa, max(0, int64(them[i])))
		if q.squared {
			a, b = a*a, b*b
		}
		sum += a*int64(weights[i]) + b*int64(weights[len(us)+i])
	}
	if q.squared {
		sum /= q.qa
	}
	score := float64(sum+int64(bias)) * q.scale / float64(q.qa*q.qb)
	return int(min(ngnn1ScoreLimit, max(-ngnn1ScoreLimit, score)))
}
