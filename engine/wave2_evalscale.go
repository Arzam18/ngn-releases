package engine

// W2MaterialScale enables material scaling for NNUE search scores.
var W2MaterialScale = 0

// Starting material in NGN exchange units, counting both sides and excluding kings.
const nnueStartingMaterial = 2 * (8*100 + 2*300 + 2*340 + 2*500 + 950)

// With divisor = base + starting material the starting-position factor is one.
var W2MaterialBase = nnueStartingMaterial
var W2MaterialDivisor = 2 * nnueStartingMaterial

// Scale the uncached STM read before search applies correction histories.
func scaleNNUESearchScore(score int, pos *Position) int {
	if W2MaterialScale == 0 || abs(score) >= MATE_IN_MAX {
		return score
	}
	material := 0
	for piece := WhitePawn; piece <= BlackQueen; piece++ {
		if piece.Type() != King {
			material += PopCount(pos.Board.pieces[piece]) * int(piece.weight())
		}
	}
	scaled := int(int64(score) * int64(W2MaterialBase+material) / int64(W2MaterialDivisor))
	// Keep static evaluations out of the mate range, even after promotions.
	return max(-MATE_IN_MAX+1, min(MATE_IN_MAX-1, scaled))
}
