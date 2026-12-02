package engine

import "bytes"

// DefaultNetName identifies the embedded NGN-trained network in UCI output.
const DefaultNetName = "<embedded>"

// DefaultNetBytes returns a copy of the embedded network file.
func DefaultNetBytes() []byte { return append([]byte(nil), defaultNetBytes...) }

// LoadDefaultNet decodes the embedded network with the same validation as EvalFile.
func LoadDefaultNet() (*NGNN1Network, error) {
	return ReadNGNN1(bytes.NewReader(defaultNetBytes))
}
