package engine

// Search v2 correction history. Entries are int16 in 1/16 cp and move by gravity toward the gap between the search
// result and the corrected static eval. Keys are piece-typed: each piece type's bitboard enters the hash separately,
// so the same squares held by different pieces land in different slots, and White's and Black's non-pawn material
// key two separate tables.

const (
	v2CorrSize  = 16384
	v2CorrShift = 64 - 14
	v2CorrLimit = 8192 // 512 cp
)

type v2Corr struct {
	pawn  [2][v2CorrSize]int16
	npW   [2][v2CorrSize]int16
	npB   [2][v2CorrSize]int16
	minor [2][v2CorrSize]int16
	major [2][v2CorrSize]int16
	cont1 [2][v2ContPieces][64]int16 // keyed by the previous move's (piece, to)
	cont2 [2][v2ContPieces][64]int16 // keyed by the move two plies back
}

// v2CorrKeys holds one node's correction slots.
type v2CorrKeys struct {
	pawn, npW, npB, minor, major int32
}

func (c *v2Corr) clear() {
	clear(c.pawn[:])
	clear(c.npW[:])
	clear(c.npB[:])
	clear(c.minor[:])
	clear(c.major[:])
	clear(c.cont1[:])
	clear(c.cont2[:])
}

func v2Mix(a, b uint64) uint64 {
	h := a*0x9fb21c651e98df25 ^ (b+0x6a09e667f3bcc909)*0xd6e8feb86659fd93
	h ^= h >> 32
	h *= 0x94d049bb133111eb
	h ^= h >> 29
	return h
}

func v2CorrIndex(h uint64) int32 { return int32(h >> v2CorrShift) }

func v2CorrKeysOf(b *Bitboard) v2CorrKeys {
	p := &b.pieces
	return v2CorrKeys{
		pawn:  v2CorrIndex(v2Mix(p[WhitePawn], p[BlackPawn])),
		npW:   v2CorrIndex(v2Mix(v2Mix(p[WhiteKnight], p[WhiteBishop]), v2Mix(p[WhiteRook], p[WhiteQueen]^v2KingMix(p[WhiteKing], 1)))),
		npB:   v2CorrIndex(v2Mix(v2Mix(p[BlackKnight], p[BlackBishop]), v2Mix(p[BlackRook], p[BlackQueen]^v2KingMix(p[BlackKing], 1)))),
		minor: v2CorrIndex(v2Mix(v2Mix(p[WhiteKnight], p[BlackKnight]), v2Mix(p[WhiteBishop]^v2KingMix(p[WhiteKing], 3), p[BlackBishop]^v2KingMix(p[BlackKing], 3)))),
		major: v2CorrIndex(v2Mix(v2Mix(p[WhiteRook], p[BlackRook]), v2Mix(p[WhiteQueen]^v2KingMix(p[WhiteKing], 5), p[BlackQueen]^v2KingMix(p[BlackKing], 5)))),
	}
}

// value returns the correction in cp for side stm, given the moves one and two plies back (EmptyMove if none).
func (c *v2Corr) value(stm Color, k *v2CorrKeys, prev1, prev2 Move) int {
	s := int(stm)
	sum := v2CorrPawn*int(c.pawn[s][k.pawn]) + v2CorrNPW*int(c.npW[s][k.npW]) + v2CorrNPB*int(c.npB[s][k.npB]) +
		v2CorrMinor*int(c.minor[s][k.minor]) + v2CorrMajor*int(c.major[s][k.major])
	if prev1 != EmptyMove {
		sum += v2CorrCont1 * int(c.cont1[s][prev1.MovingPiece()][prev1.Destination()])
	}
	if prev2 != EmptyMove {
		sum += v2CorrCont2 * int(c.cont2[s][prev2.MovingPiece()][prev2.Destination()])
	}
	v := sum / (1024 * 16)
	return max(-v2CorrMaxCP, min(v2CorrMaxCP, v))
}

func v2CorrGravity(e *int16, step int) {
	mag := step
	if mag < 0 {
		mag = -mag
	}
	v := int(*e)
	v += step - v*mag/v2CorrLimit
	*e = int16(v)
}

// update nudges every table toward diff = searchScore - correctedEval (cp) at depth d.
func (c *v2Corr) update(stm Color, k *v2CorrKeys, prev1, prev2 Move, diff, depth int) {
	step := diff * 16 * depth / v2CorrUpdDiv
	step = max(-v2CorrLimit/4, min(v2CorrLimit/4, step))
	s := int(stm)
	v2CorrGravity(&c.pawn[s][k.pawn], step)
	v2CorrGravity(&c.npW[s][k.npW], step)
	v2CorrGravity(&c.npB[s][k.npB], step)
	v2CorrGravity(&c.minor[s][k.minor], step)
	v2CorrGravity(&c.major[s][k.major], step)
	if prev1 != EmptyMove {
		v2CorrGravity(&c.cont1[s][prev1.MovingPiece()][prev1.Destination()], step)
	}
	if prev2 != EmptyMove {
		v2CorrGravity(&c.cont2[s][prev2.MovingPiece()][prev2.Destination()], step)
	}
}

// v2KingMix folds a king bitboard into a correction key by a left shift, so a king on the top ranks adds nothing.
// Rotating instead, which keeps every king square, measured no better (11/30 bisect).
func v2KingMix(k uint64, r int) uint64 {
	return k << uint(r)
}
