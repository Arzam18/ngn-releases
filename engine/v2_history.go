package engine

import (
	"math"
	"sync"
)

// Search v2 history tables. All entries are int16 and move by the gravity rule
// e += b - e*|b|/max, which keeps every entry inside (-max, max) without a clamp.

const (
	v2HistLimit    = 16384
	v2PawnBuckets  = 512
	v2ContPieces   = 13
	v2NoThreatBits = 0
)

type v2ContTable = [v2ContPieces][64]int16

type v2History struct {
	main    [2][64][64][4]int16                    // side, from, to, threat bits (from attacked, to attacked)
	capture [v2ContPieces][64][7]int16             // moving piece, to, captured type
	cont    [v2ContPieces][64]v2ContTable          // previous (piece, to) -> (piece, to)
	pawn    [v2PawnBuckets][v2ContPieces][64]int16 // pawn-structure bucket, piece, to
	counter [v2ContPieces][64]Move                 // previous (piece, to) -> refutation
}

func (h *v2History) clear() {
	clear(h.main[:])
	clear(h.capture[:])
	clear(h.cont[:])
	clear(h.pawn[:])
	clear(h.counter[:])
}

func v2Gravity(e *int16, bonus int) {
	if bonus > v2HistLimit {
		bonus = v2HistLimit
	} else if bonus < -v2HistLimit {
		bonus = -v2HistLimit
	}
	mag := bonus
	if mag < 0 {
		mag = -mag
	}
	v := int(*e)
	v += bonus - v*mag/v2HistLimit
	*e = int16(v)
}

func v2HistBonus(depth int) int {
	return min(v2HistBonusMul*depth-v2HistBonusSub, v2HistBonusMax)
}

func v2HistMalus(depth int) int {
	return min(v2HistMalusMul*depth-v2HistMalusSub, v2HistMalusMax)
}

func v2PawnBucket(pawnKey uint64) int {
	return int((pawnKey * 0x9e3779b97f4a7c15) >> (64 - 9))
}

// v2LMR holds the reduction tables in 1/1024 ply: [noisy][depth][moveNumber]. Every worker reads it; only
// v2EnsureLMR writes it.
var v2LMR [2][64][64]int32

var (
	v2LMRMu  sync.Mutex
	v2LMRSig [4]int // the LMR spins v2LMR was last built from
)

// v2EnsureLMR rebuilds v2LMR if the LMR spins changed since the last build. Each worker calls it before its search
// starts; the rebuild is serialized, so with several threads only the first worker rebuilds and the rest find it
// current. At unchanged spins it never writes, so searching workers never see a write.
func v2EnsureLMR() {
	sig := [4]int{v2LRQuietBase, v2LRQuietMul, v2LRNoisyBase, v2LRNoisyMul}
	v2LMRMu.Lock()
	defer v2LMRMu.Unlock()
	if sig != v2LMRSig {
		v2InitLMR()
		v2LMRSig = sig
	}
}

func v2InitLMR() {
	for d := 1; d < 64; d++ {
		for m := 1; m < 64; m++ {
			ll := math.Log(float64(d)) * math.Log(float64(m))
			v2LMR[0][d][m] = int32(float64(v2LRQuietBase) + float64(v2LRQuietMul)*ll)
			v2LMR[1][d][m] = int32(float64(v2LRNoisyBase) + float64(v2LRNoisyMul)*ll)
		}
	}
}

func init() { v2EnsureLMR() }

// v2PieceValue is the capture-ordering value of each piece type (index PieceType).
var v2PieceValue = [7]int{0, 100, 320, 330, 500, 950, 0}
