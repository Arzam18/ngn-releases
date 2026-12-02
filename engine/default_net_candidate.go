// Release builds pass -tags=ngn_candidate; in this public tree the tag only changes the recorded build setting.

package engine

import (
	"crypto/sha256"
	_ "embed"
	"fmt"
)

// The release network and parameter profile are committed under candidate_assets/.
//
//go:embed candidate_assets/net.nnue
var defaultNetBytes []byte

//go:embed candidate_assets/profile.txt
var candidateProfile string

// DefaultNetSHA256 is the digest of the embedded network file.
var DefaultNetSHA256 = fmt.Sprintf("%x", sha256.Sum256(defaultNetBytes))

const reportEmbeddedNetSHA256 = true

// DefaultNetBackend reports the embedded network's evaluator.
func DefaultNetBackend() (string, error) {
	net, err := LoadDefaultNet()
	if err != nil {
		return "", err
	}
	return net.backendName(), nil
}
