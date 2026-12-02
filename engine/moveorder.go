package engine

import "math"

// Correction-history tables are keyed by side to move and a hashed board feature.
const (
	corrHistSize  = 16384 // 2^14 slots per side
	corrHistMask  = corrHistSize - 1
	corrHistLimit = 1024 // clamp on the stored EMA entry (Stockfish CORRECTION_HISTORY_LIMIT)
)

// workerHistory owns the mutable search heuristics for one SearchEngine worker.
// Its tables persist across searches on that engine and are reset only at the same
// explicit lifecycle points as before. Keeping the complete heuristic family together
// prevents ordering, correction, killer, counter, and predecessor state from crossing
// engine instances.
type workerHistory struct {
	// v2 is the search v2 state (histories, corrections, stack), allocated on first v2 search.
	v2 *v2State
	// Main quiet history indexed by [piece][to].
	historyTable [13][64]int
	// Near-root quiet cutoff history, indexed by [ply][from][to].
	lowPlyHistory [lowPlyCount][64][64]int
	// Pawn-context history contributes to quiet ordering only.
	pawnQuietHistory [pawnQuietBuckets][13][64]int16
	// Continuation and follow-up histories retain the exact [previous move][move]
	// dimensions used by the package-owned implementation.
	continuationHistory [13][64][13][64]int
	followupHistory     [13][64][13][64]int

	pawnCorrectionHistory         [2][corrHistSize]int
	nonPawnCorrectionHistory      [2][corrHistSize]int
	minorCorrectionHistory        [2][corrHistSize]int
	majorCorrectionHistory        [2][corrHistSize]int
	continuationCorrectionHistory [2][13][64]int
	captureHistory                [13][64][13]int
	killerMoves                   [MaximumDepth][2]Move
	counterMoves                  [64][64]Move
	lastMovePlayed                Move
}

// pawnCorrectionIndex hashes both colors' pawn bitboards into a correction-table slot.
func pawnCorrectionIndex(whitePawns, blackPawns uint64) int {
	key := whitePawns*0x9E3779B97F4A7C15 ^ blackPawns*0xC2B2AE3D27D4EB4F
	key ^= key >> 29
	return int(key & corrHistMask)
}

// correctionValue returns the centipawn adjustment to add to the static eval. The
// NGN chooses 3/64 as a neutral round placeholder for later NGN tuning.
// A saturated entry (±corrHistLimit) yields at most ±48 cp.
func (h *workerHistory) correctionValue(stm Color, idx int) int {
	return h.pawnCorrectionHistory[stm][idx] * tunePawnCorrectionWeight / 64
}

// correctedStandPat is the raw eval plus the side-to-move's pawn-structure, non-pawn AND
// minor-piece corrections — the same backed-up static value interior nodes use (search.go ~1353). T4:
// qsearch applies it at the !inCheck stand-pat and the qDepth cap-return so the whole search
// backs up corrected statics (was: qsearch returned the raw eval, discarding the correction).
// The ply>=MaximumDepth emergency cap stays RAW — it fires before inCheck is known, and an
// in-check static must never be corrected. The eval cache is unaffected — the correction is
// added outside it.
func (h *workerHistory) correctedStandPat(pos *Position, evaluator *workerEvaluator) int {
	return h.correctedStandPatPrevious(pos, evaluator, EmptyMove)
}

func (h *workerHistory) correctedStandPatPrevious(pos *Position, evaluator *workerEvaluator, previous Move) int {
	stm := pos.Turn()
	return h.moreCorrection(pos, previous) + evaluator.searchStaticEval(pos) +
		h.correctionValue(stm, pawnCorrectionIndex(pos.Board.pieces[WhitePawn], pos.Board.pieces[BlackPawn])) +
		h.nonPawnCorrectionValue(stm, nonPawnCorrectionIndex(pos.Board.WhiteOccupancy()&^pos.Board.pieces[WhitePawn], pos.Board.BlackOccupancy()&^pos.Board.pieces[BlackPawn])) +
		h.minorCorrectionValue(stm, minorCorrectionIndex(pos.Board.pieces[WhiteKnight]|pos.Board.pieces[WhiteBishop], pos.Board.pieces[BlackKnight]|pos.Board.pieces[BlackBishop]))
}

// updatePawnCorrection nudges a slot toward the observed (searchScore - staticEval) gap
// with a depth-weighted, gravity-damped EMA (Stockfish StatsEntry form) that keeps the
// entry bounded in roughly [-corrHistLimit, corrHistLimit].
func (h *workerHistory) updatePawnCorrection(stm Color, idx, diff, depth int) {
	bonus := diff * depth / 8
	if bonus > corrHistLimit/4 {
		bonus = corrHistLimit / 4
	} else if bonus < -corrHistLimit/4 {
		bonus = -corrHistLimit / 4
	}
	mag := bonus
	if mag < 0 {
		mag = -mag
	}
	e := &h.pawnCorrectionHistory[stm][idx]
	*e += bonus - (*e)*mag/corrHistLimit
}

// correctionUpdateEligible is the legacy directional check shared by the tables.
func correctionUpdateEligible(staticEval, bestScore, beta int, bestMove Move, inCheck bool) bool {
	return !inCheck && (bestMove == EmptyMove || !bestMove.IsCapture()) &&
		((bestScore < staticEval && bestScore < beta) || (bestScore > staticEval && bestMove != EmptyMove))
}

func (h *workerHistory) maybeUpdatePawnCorrection(stm Color, idx, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool) {
	if correctionUpdateEligible(staticEval, bestScore, beta, bestMove, inCheck) {
		h.updatePawnCorrection(stm, idx, bestScore-staticEval, depth)
	}
}

// Non-pawn correction history: identical mechanism to pawnCorrectionHistory but keyed on
// each side's NON-pawn piece placement (knights..king). The pawn key is blind to recurring
// eval errors that depend on piece configuration (e.g. a persistently mis-valued knight
// outpost or rook battery); this is an independent second corrector summed alongside it.
// It rides the SAME fixed T4 plumbing as the pawn term — applied at the qsearch stand-pat
// (via correctedStandPat) and the interior static-eval site, and learned from the pre-S7
// corrStaticEval — which is the whole point of the retest.

// nonPawnCorrectionIndex hashes both sides' non-pawn occupancy into a slot. Distinct
// mixing constants (murmur3 finalizers) from pawnCorrectionIndex so the two tables alias
// independently.
func nonPawnCorrectionIndex(whiteNonPawn, blackNonPawn uint64) int {
	key := whiteNonPawn*0xFF51AFD7ED558CCD ^ blackNonPawn*0xC4CEB9FE1A85EC53
	key ^= key >> 29
	return int(key & corrHistMask)
}

func (h *workerHistory) nonPawnCorrectionValue(stm Color, idx int) int {
	return h.nonPawnCorrectionHistory[stm][idx] * tuneNonPawnCorrectionWeight / 64
}

func (h *workerHistory) updateNonPawnCorrection(stm Color, idx, diff, depth int) {
	bonus := diff * depth / 8
	if bonus > corrHistLimit/4 {
		bonus = corrHistLimit / 4
	} else if bonus < -corrHistLimit/4 {
		bonus = -corrHistLimit / 4
	}
	mag := bonus
	if mag < 0 {
		mag = -mag
	}
	e := &h.nonPawnCorrectionHistory[stm][idx]
	*e += bonus - (*e)*mag/corrHistLimit
}

func (h *workerHistory) maybeUpdateNonPawnCorrection(stm Color, idx, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool) {
	if correctionUpdateEligible(staticEval, bestScore, beta, bestMove, inCheck) {
		h.updateNonPawnCorrection(stm, idx, bestScore-staticEval, depth)
	}
}

// Minor-piece correction history: same mechanism, keyed on each side's MINOR-piece
// (knight+bishop) placement. A finer key than nonPawn (which lumps every non-pawn into
// one slot): it sharpens corrections for recurring minor-piece configuration errors
// (outposts, bad bishops, knight-vs-bishop imbalances) that the coarse key aliases away.
// Independent third corrector summed alongside the pawn and non-pawn terms. Rides the SAME
// fixed T4 plumbing — applied at the qsearch stand-pat (via correctedStandPat) and the
// interior static-eval site, and learned from the pre-S7 corrStaticEval.

// minorCorrectionIndex hashes both sides' minor occupancy into a slot, with a third
// distinct constant pair (the other splitmix64 finalizers) so it aliases independently.
func minorCorrectionIndex(whiteMinors, blackMinors uint64) int {
	key := whiteMinors*0xBF58476D1CE4E5B9 ^ blackMinors*0x94D049BB133111EB
	key ^= key >> 29
	return int(key & corrHistMask)
}

func (h *workerHistory) minorCorrectionValue(stm Color, idx int) int {
	return h.minorCorrectionHistory[stm][idx] * tuneMinorCorrectionWeight / 64
}

func (h *workerHistory) updateMinorCorrection(stm Color, idx, diff, depth int) {
	bonus := diff * depth / 8
	if bonus > corrHistLimit/4 {
		bonus = corrHistLimit / 4
	} else if bonus < -corrHistLimit/4 {
		bonus = -corrHistLimit / 4
	}
	mag := bonus
	if mag < 0 {
		mag = -mag
	}
	e := &h.minorCorrectionHistory[stm][idx]
	*e += bonus - (*e)*mag/corrHistLimit
}

func (h *workerHistory) maybeUpdateMinorCorrection(stm Color, idx, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool) {
	if correctionUpdateEligible(staticEval, bestScore, beta, bestMove, inCheck) {
		h.updateMinorCorrection(stm, idx, bestScore-staticEval, depth)
	}
}

// Major placement and the preceding move provide independent correction contexts.
func majorCorrectionIndex(pos *Position) int {
	w := pos.Board.pieces[WhiteRook] | pos.Board.pieces[WhiteQueen]
	b := pos.Board.pieces[BlackRook] | pos.Board.pieces[BlackQueen]
	return nonPawnCorrectionIndex(w, b)
}

func (h *workerHistory) moreCorrection(pos *Position, previous Move) int {
	if T1104CorrMore == 0 {
		return 0
	}
	stm := pos.Turn()
	value := h.majorCorrectionHistory[stm][majorCorrectionIndex(pos)] * 3 / 64
	if previous != EmptyMove {
		value += h.continuationCorrectionHistory[stm][previous.MovingPiece()][previous.Destination()] * 3 / 64
	}
	return value
}

func updateMoreEntry(e *int, diff, depth int) {
	bonus := diff * depth / 8
	if bonus > corrHistLimit/4 {
		bonus = corrHistLimit / 4
	} else if bonus < -corrHistLimit/4 {
		bonus = -corrHistLimit / 4
	}
	mag := bonus
	if mag < 0 {
		mag = -mag
	}
	*e += bonus - *e*mag/corrHistLimit
}

func (h *workerHistory) maybeUpdateMore(pos *Position, previous Move, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool) {
	if correctionUpdateEligible(staticEval, bestScore, beta, bestMove, inCheck) {
		h.updateMore(pos, previous, bestScore-staticEval, depth)
	}
}

func (h *workerHistory) updateMore(pos *Position, previous Move, diff, depth int) {
	if T1104CorrMore == 0 {
		return
	}
	stm := pos.Turn()
	updateMoreEntry(&h.majorCorrectionHistory[stm][majorCorrectionIndex(pos)], diff, depth)
	if previous != EmptyMove {
		updateMoreEntry(&h.continuationCorrectionHistory[stm][previous.MovingPiece()][previous.Destination()], diff, depth)
	}
}

// updateCorrections applies the node's bound to all correction histories.
func (info *SearchInfo) updateCorrections(pos *Position, previous Move, pawnIdx, nonPawnIdx, minorIdx, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool, bound NodeType) {
	if !correctionUpdateEligible(staticEval, bestScore, beta, bestMove, inCheck) {
		return
	}
	diff := bestScore - staticEval
	if CorrBoundGuard != 0 && (abs(bestScore) >= MATE_IN_MAX || bestMove.PromoType() != NoType || (bound == UpperBound && diff > 0)) {
		info.CorrectionSuppressed++
		return
	}
	direction := 0
	if diff > 0 {
		direction = 1
	}
	info.CorrectionUpdates[bound][direction]++
	stm := pos.Turn()
	info.history.updatePawnCorrection(stm, pawnIdx, diff, depth)
	info.history.updateNonPawnCorrection(stm, nonPawnIdx, diff, depth)
	info.history.updateMinorCorrection(stm, minorIdx, diff, depth)
	info.history.updateMore(pos, previous, diff, depth)
}

// Killer moves table for move ordering heuristic.
// killerMoves[ply][slot] stores killer moves keyed by PLY (distance from root), 2 per ply.
// Keying by ply (not remaining depth) is what lets a quiet refutation found at one node be
// tried at its siblings/cousins at the same distance from root; keying by remaining depth
// instead aliased every same-draft node tree-wide (positions nothing alike sharing slots).

// Counter moves table for move ordering heuristic
// counterMoves[from][to] stores the best counter move to moves from 'from' to 'to'

// Track the last move played for counter move heuristic

// historyMax bounds every history entry. gravityUpdate asymptotes entries toward
// ±historyMax instead of letting them grow until a cap event; 8192 keeps the live
// scale identical to the old clamp, so the ordering bands (killers 25000, counters
// 30000) and the history-pruning/LMR thresholds stay calibrated.
const historyMax = 8192

// gravityUpdate applies the standard bounded history update: the entry moves by
// bonus, decayed in proportion to its current magnitude. Equilibrium at ±historyMax,
// recent results outweigh stale ones, and there is no table-wide halving cliff (the
// old ageHistoryTable erased ALL relative ordering info whenever any single entry
// crossed the cap, and the per-entry /2 did the same locally).
func gravityUpdate(e *int, bonus int) {
	if bonus > tuneHistoryBonusCap {
		bonus = tuneHistoryBonusCap
	} else if bonus < -tuneHistoryBonusCap {
		bonus = -tuneHistoryBonusCap
	}
	mag := bonus
	if mag < 0 {
		mag = -mag
	}
	*e += bonus - (*e)*mag/historyMax
}

// UpdateHistoryTable increases the history score for a move that caused a cutoff
func (h *workerHistory) UpdateHistoryTable(move Move, prevMove Move, prev2 Move, depth int, distant ...Move) {
	if move.IsCapture() || move.PromoType() != NoType {
		return
	}
	piece := move.MovingPiece()
	to := move.Destination()
	bonus := depth * depth
	h.updateDistantHistory(move, bonus, distant)
	gravityUpdate(&h.historyTable[piece][to], bonus)
	if prevMove != EmptyMove {
		gravityUpdate(&h.continuationHistory[prevMove.MovingPiece()][prevMove.Destination()][piece][to], bonus)
	}
	if prev2 != EmptyMove {
		gravityUpdate(&h.followupHistory[prev2.MovingPiece()][prev2.Destination()][piece][to], bonus)
	}
}

// PenalizeHistoryTable decreases the history score for moves that didn't cause cutoff
func (h *workerHistory) PenalizeHistoryTable(move Move, prevMove Move, prev2 Move, depth int, distant ...Move) {
	if move.IsCapture() || move.PromoType() != NoType {
		return
	}
	piece := move.MovingPiece()
	to := move.Destination()
	penalty := depth * depth
	h.updateDistantHistory(move, -penalty, distant)
	gravityUpdate(&h.historyTable[piece][to], -penalty)
	if prevMove != EmptyMove {
		gravityUpdate(&h.continuationHistory[prevMove.MovingPiece()][prevMove.Destination()][piece][to], -penalty)
	}
	if prev2 != EmptyMove {
		gravityUpdate(&h.followupHistory[prev2.MovingPiece()][prev2.Destination()][piece][to], -penalty)
	}
}

// GetHistoryScore returns the history score for a move, summing the main
// [piece][to] history with the continuation [prev-piece][prev-to][piece][to]
// and follow-up [prev2-piece][prev2-to][piece][to] tables when those moves are
// available. These near contexts get full weight; the optional distant
// contexts contribute half weight through the same follow-up table.
func (h *workerHistory) GetHistoryScore(move Move, prevMove Move, prev2 Move, distant ...Move) int {
	if move.IsCapture() || move.PromoType() != NoType {
		return 0
	}
	piece := move.MovingPiece()
	to := move.Destination()
	score := h.historyTable[piece][to] + h.distantHistoryScore(piece, to, distant)
	if prevMove != EmptyMove {
		score += h.continuationHistory[prevMove.MovingPiece()][prevMove.Destination()][piece][to]
	}
	if prev2 != EmptyMove {
		score += h.followupHistory[prev2.MovingPiece()][prev2.Destination()][piece][to]
	}
	return score
}

// Plies four and six, like ply two, are moves by the current side. Reuse
// followupHistory for these contexts; no additional per-worker table is needed.
// Each distant context contributes half an entry and learns at half the capped
// bonus rate. Empty moves (including null moves) provide no context.
func (h *workerHistory) distantHistoryScore(piece Piece, to Square, distant []Move) int {
	if T1104ContPlies == 0 {
		return 0
	}
	score := 0
	for _, previous := range distant {
		if previous != EmptyMove {
			score += h.followupHistory[previous.MovingPiece()][previous.Destination()][piece][to] / 2
		}
	}
	return score
}

func (h *workerHistory) updateDistantHistory(move Move, bonus int, distant []Move) {
	if T1104ContPlies == 0 {
		return
	}
	bonus = max(-tuneHistoryBonusCap, min(tuneHistoryBonusCap, bonus)) / 2
	for _, previous := range distant {
		if previous != EmptyMove {
			gravityUpdate(&h.followupHistory[previous.MovingPiece()][previous.Destination()][move.MovingPiece()][move.Destination()], bonus)
		}
	}
}

// Capture history: indexed by [moving-piece][to][captured-piece]. The quiet history
// tables above skip captures, so without this captures are ordered by SEE alone. This
// adds a learned tie-breaker — captures that repeatedly cause cutoffs in this search are
// tried earlier among captures of similar SEE. Gravity-clamped like the quiet tables.

func (h *workerHistory) captureHistoryScore(move Move) int {
	return h.captureHistory[move.MovingPiece()][move.Destination()][move.CapturedPiece()]
}

// UpdateCaptureHistory rewards a capture that caused a beta cutoff.
func (h *workerHistory) UpdateCaptureHistory(move Move, depth int) {
	gravityUpdate(&h.captureHistory[move.MovingPiece()][move.Destination()][move.CapturedPiece()], depth*depth)
}

// PenalizeCaptureHistory decreases a tried capture that did not cause the cutoff.
func (h *workerHistory) PenalizeCaptureHistory(move Move, depth int) {
	gravityUpdate(&h.captureHistory[move.MovingPiece()][move.Destination()][move.CapturedPiece()], -(depth * depth))
}

// ClearHistoryTable resets both history tables (used between games)
func (h *workerHistory) ClearHistoryTable() {
	if h.v2 != nil {
		h.v2.clear()
	}
	clear(h.lowPlyHistory[:])
	clear(h.pawnQuietHistory[:])
	for i := range h.historyTable {
		for j := range h.historyTable[i] {
			h.historyTable[i][j] = 0
		}
	}
	for i := range h.continuationHistory {
		for j := range h.continuationHistory[i] {
			for k := range h.continuationHistory[i][j] {
				for l := range h.continuationHistory[i][j][k] {
					h.continuationHistory[i][j][k][l] = 0
				}
			}
		}
	}
	for i := range h.followupHistory {
		for j := range h.followupHistory[i] {
			for k := range h.followupHistory[i][j] {
				for l := range h.followupHistory[i][j][k] {
					h.followupHistory[i][j][k][l] = 0
				}
			}
		}
	}
	for i := range h.pawnCorrectionHistory {
		for j := range h.pawnCorrectionHistory[i] {
			h.pawnCorrectionHistory[i][j] = 0
		}
	}
	for i := range h.nonPawnCorrectionHistory {
		for j := range h.nonPawnCorrectionHistory[i] {
			h.nonPawnCorrectionHistory[i][j] = 0
		}
	}
	for i := range h.minorCorrectionHistory {
		for j := range h.minorCorrectionHistory[i] {
			h.minorCorrectionHistory[i][j] = 0
		}
	}
	h.majorCorrectionHistory = [2][corrHistSize]int{}
	h.continuationCorrectionHistory = [2][13][64]int{}
	for i := range h.captureHistory {
		for j := range h.captureHistory[i] {
			for k := range h.captureHistory[i][j] {
				h.captureHistory[i][j][k] = 0
			}
		}
	}
}

// UpdateKillerMoves stores a move that caused a beta cutoff as a killer move at the node's ply
func (h *workerHistory) UpdateKillerMoves(move Move, ply int) {
	// Only store quiet moves as killer moves
	if !move.IsCapture() && move.PromoType() == NoType && ply >= 0 && ply < MaximumDepth {
		// Check if this move is already stored as first killer
		if h.killerMoves[ply][0] == move {
			return
		}

		// Shift moves down: second killer becomes first, new move becomes second
		h.killerMoves[ply][1] = h.killerMoves[ply][0]
		h.killerMoves[ply][0] = move
	}
}

// IsKillerMove checks if a move is a killer move at the given ply
func (h *workerHistory) IsKillerMove(move Move, ply int) bool {
	if ply < 0 || ply >= MaximumDepth {
		return false
	}
	return h.killerMoves[ply][0] == move || h.killerMoves[ply][1] == move
}

// ClearKillerMoves resets the killer moves table
func (h *workerHistory) ClearKillerMoves() {
	for i := range h.killerMoves {
		h.killerMoves[i][0] = EmptyMove
		h.killerMoves[i][1] = EmptyMove
	}
}

// UpdateCounterMove stores a move as the best counter to the given previous move
func (h *workerHistory) UpdateCounterMove(counterMove Move, previousMove Move) {
	// Only store quiet moves as counter moves
	if !counterMove.IsCapture() && counterMove.PromoType() == NoType && previousMove != EmptyMove {
		from := previousMove.Source()
		to := previousMove.Destination()
		h.counterMoves[from][to] = counterMove
	}
}

// GetCounterMove returns the counter move for the given previous move
func (h *workerHistory) GetCounterMove(previousMove Move) Move {
	if previousMove == EmptyMove {
		return EmptyMove
	}
	from := previousMove.Source()
	to := previousMove.Destination()
	return h.counterMoves[from][to]
}

// IsCounterMove checks if a move is the counter move to the previous move
func (h *workerHistory) IsCounterMove(move Move, previousMove Move) bool {
	return h.GetCounterMove(previousMove) == move && move != EmptyMove
}

// SetLastMovePlayed sets the last move played for counter move heuristic
func (h *workerHistory) SetLastMovePlayed(move Move) {
	h.lastMovePlayed = move
}

// GetLastMovePlayed returns the last move played
func (h *workerHistory) GetLastMovePlayed() Move {
	return h.lastMovePlayed
}

// ClearCounterMoves resets the counter moves table
func (h *workerHistory) ClearCounterMoves() {
	for i := range h.counterMoves {
		for j := range h.counterMoves[i] {
			h.counterMoves[i][j] = EmptyMove
		}
	}
	h.lastMovePlayed = EmptyMove
}

// Single-pass move ordering with enhanced SEE integration
// Orders moves in one pass using scores, with captures ordered by SEE value
func (h *workerHistory) orderMovesSinglePass(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, pos *Position) []Move {
	if len(moves) == 0 {
		return moves
	}

	// Use zero-allocation buffer version internally
	var buffer [256]Move
	count := h.orderMovesSinglePassIntoBuffer(moves, depth, previousMove, ttMove, ttHit, buffer[:], pos)

	// Return a copy of the ordered moves (only allocation, but tests need owned slice)
	result := make([]Move, count)
	copy(result, buffer[:count])
	return result
}

// Zero-allocation single-pass ordering into caller-provided buffer. Scores every move then
// fully sorts; used at the root and wherever the entire ordered list is consumed.
func (h *workerHistory) orderMovesSinglePassIntoBuffer(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, out []Move, pos *Position) int {
	// Use a fixed-size array for scoring to avoid allocations
	var scores [256]int
	n, _ := h.scoreMovesIntoBuffer(moves, depth, previousMove, EmptyMove, ttMove, ttHit, out, scores[:], pos, false)
	for i := 0; i < n-1; i++ {
		selectNextMove(out, scores[:], n, i)
	}
	return n
}

// captureOrderScoreParts combines the SEE value and the capture-history
// tie-breaker into the capture ordering score: SEE-banded. Winning/equal
// captures sit at >= 80000 (above killers/counters); LOSING captures sit at
// ~-40000 — below every quiet (history sum bottoms out at -24576) — so a
// quiet with any history outranks a piece sacrifice that SEE already calls
// bad. All references order this way (Weiss/Ethereal/CounterGo/SF staged-gen).
// The history term stays secondary to SEE inside each band.
func captureOrderScoreParts(seeValue, chScore int) int {
	if seeValue >= 0 {
		return 80000 + seeValue + 1000 + chScore
	}
	return -40000 + seeValue + 1000 + chScore
}

// captureOrderScore is the eager form: both parts read at scoring time.
func (h *workerHistory) captureOrderScore(pos *Position, move Move) int {
	return captureOrderScoreParts(staticExchangeEvaluation(pos, move), h.captureHistoryScore(move)/8)
}

// unscoredCaptureBase marks a capture whose SEE swap loop was deferred (lazySEE).
// The capture-history tie-breaker is NOT deferred — it is read at scoring time and
// band-encoded next to the sentinel — because the table mutates as earlier moves'
// subtrees are searched (a deferred read would see fresher history than the eager
// path and change the order: not node-identical). SEE itself is a pure function of
// the position, which is unchanged at this node, so deferring it is exact.
// The band sits near -2^30, far below every real score (quiets bottom out near
// -24576; losing captures near -41000), so no real score can land in it.
const unscoredCaptureBase = -(1 << 30)

// The low byte breaks score ties in favor of the earlier slot. The active
// list has at most 256 moves and real ordering scores fit in a signed 24-bit
// integer, including the largest possible history and SEE contributions.
const (
	moveOrderIndexBits = 8
	moveOrderIndexMask = (1 << moveOrderIndexBits) - 1
)

// materializeCaptureScores finalizes lazy SEE and packs real scores with
// their indices. It returns the winner, so first selection needs no scan.
// The caller has already swapped any selected TT move out of this tail.
func materializeCaptureScores(out []Move, scores []int, i int, pos *Position) int {
	best := math.MinInt
	for offset, score := range scores[i:] {
		j := i + offset
		if score >= unscoredCaptureBase-(1<<16) && score <= unscoredCaptureBase+(1<<16) {
			score = captureOrderScoreParts(staticExchangeEvaluation(pos, out[j]), score-unscoredCaptureBase)
		}
		key := score<<moveOrderIndexBits | (moveOrderIndexMask - j)
		scores[j] = key
		best = max(best, key)
	}
	return best
}

// selectNextMoveKey scans independent lanes to shorten the dependency chain of
// the maximum reduction. Each key already carries its tie-breaking index.
//
//go:noinline
func selectNextMoveKey(scores []int) int {
	a, b, c, d := scores[0], math.MinInt, math.MinInt, math.MinInt
	scores = scores[1:]
	for len(scores) >= 4 {
		a = max(a, scores[0])
		b = max(b, scores[1])
		c = max(c, scores[2])
		d = max(d, scores[3])
		scores = scores[4:]
	}
	best := max(max(a, b), max(c, d))
	for _, key := range scores {
		best = max(best, key)
	}
	return best
}

func selectNextMoveByKey(out []Move, scores []int, i, best int) {
	j := moveOrderIndexMask - (best & moveOrderIndexMask)
	if j != i {
		// Preserve the new slot's tie-break when the old front moves to j.
		// Slot i leaves the active tail and its score is no longer read.
		scores[j] = scores[i]&^moveOrderIndexMask | (best & moveOrderIndexMask)
		out[i], out[j] = out[j], out[i]
	}
}

// Missing contexts contribute zero through the same lookup as populated rows.
var zeroQuietHistory [13][64]int
var zeroPawnQuietHistory [13][64]int16

// scoreMovesIntoBuffer writes each move and its ordering score into the parallel out/scores
// buffers WITHOUT sorting. The search drives the sort incrementally via selectNextMove so the
// O(n^2) selection tail past a beta cutoff is never paid. Returns the number of moves written
// and the index of the TT move within out[] (or -1 if absent), so the caller can hoist it to
// the front in O(1) rather than rescanning for it in selectNextMove(oi=0).
//
//go:noinline
func (h *workerHistory) scoreMovesIntoBuffer(moves []Move, ply int, previousMove Move, prev2 Move, ttMove Move, ttHit bool, out []Move, scores []int, pos *Position, lazySEE bool, distant ...Move) (int, int) {
	n := len(moves)
	if n == 0 || len(out) < n || len(scores) < n {
		return 0, -1
	}

	// Resolve the position and previous-move indices once for the whole list.
	contHist, fuHist := &zeroQuietHistory, &zeroQuietHistory
	if previousMove != EmptyMove {
		contHist = &h.continuationHistory[previousMove.MovingPiece()][previousMove.Destination()]
	}
	if prev2 != EmptyMove {
		fuHist = &h.followupHistory[prev2.MovingPiece()][prev2.Destination()]
	}
	pawnHist := &zeroPawnQuietHistory
	if pos != nil {
		pawnHist = &h.pawnQuietHistory[pawnQuietIndex(pos)]
	}

	// Hoist the loop-invariant counter move and killer slots out of the per-move loop.
	// previousMove and ply are constant for the whole list, so each quiet move becomes
	// two equality tests instead of re-indexing counterMoves[from][to] and the killer
	// table (with its bounds check) every iteration. EmptyMove never matches a real
	// generated quiet move, so the guards below are bit-identical to IsCounterMove /
	// IsKillerMove.
	counterMove := h.GetCounterMove(previousMove)
	var killer0, killer1 Move
	if ply >= 0 && ply < MaximumDepth {
		killer0 = h.killerMoves[ply][0]
		killer1 = h.killerMoves[ply][1]
	}

	// The search orders the generated moves in place. Root callers use a
	// separate output buffer.
	out, scores = out[:n], scores[:n]
	if &out[0] != &moves[0] {
		copy(out, moves)
	}
	const tagOrPromotionMask Move = (1 << 7) - 1 // Packed tag and promotion fields.
	ttIndex := -1
	for i, move := range out {
		var score int
		switch {
		case move == ttMove && ttHit:
			score = 100000
			ttIndex = i
		case move&tagOrPromotionMask == 0 || (CastleOrder != 0 && move.IsCastle()):
			if move == counterMove && counterMove != EmptyMove {
				score += 30000
			}
			if move == killer0 || move == killer1 {
				score += 25000
			}

			piece, to := move.MovingPiece(), move.Destination()
			score += h.historyTable[piece][to] + contHist[piece][to] + fuHist[piece][to] + int(pawnHist[piece][to])/2
		case move.Tag()&(Capture|EnPassant) != 0:
			if lazySEE {
				// Store the scoring-time history before any subtree can update it.
				score = unscoredCaptureBase + h.captureHistoryScore(move)/8
			} else {
				score = h.captureOrderScore(pos, move)
			}
		case move.PromoType() != NoType:
			promotion := move.PromoType()
			weight := int(GetPiece(promotion, move.MovingPiece().Color()).Weight())
			if promotion == Queen {
				score = 90000 + weight
			} else {
				score = 70000 + weight
			}
		default:
			// The remaining tags are castling flags.
			score = 50000
		}

		scores[i] = score
	}

	if T1104LowPly != 0 && ply >= 0 && ply < lowPlyCount {
		history := &h.lowPlyHistory[ply]
		for i, move := range out {
			if move&tagOrPromotionMask == 0 && !(move == ttMove && ttHit) {
				scores[i] += history[move.Source()][move.Destination()]
			}
		}
	}

	// Distant history is optional. Each active context resolves its row once
	// and adds half its value to the quiet scores already in the buffer.
	if T1104ContPlies != 0 {
		for _, previous := range distant {
			if previous == EmptyMove {
				continue
			}
			history := &h.followupHistory[previous.MovingPiece()][previous.Destination()]
			for i, move := range out {
				if (move&tagOrPromotionMask == 0 || (CastleOrder != 0 && move.IsCastle())) && !(move == ttMove && ttHit) {
					scores[i] += history[move.MovingPiece()][move.Destination()] / 2
				}
			}
		}
	}

	return n, ttIndex
}

// selectNextMove performs one selection-sort step: it scans out[i:n] for the highest score
// and swaps that entry (and its score) into position i. Calling it for i = 0,1,2,... yields
// moves in the exact order a full selection sort produces, so the search can stop as soon as
// a beta cutoff fires instead of sorting the whole list. The first occurrence of the
// maximum wins ties, preserving the order of incremental selection.
func selectNextMove(out []Move, scores []int, n, i int) {
	maxScore := scores[i]
	for _, score := range scores[i+1 : n] {
		maxScore = max(maxScore, score)
	}
	maxIdx := i
	for scores[maxIdx] != maxScore {
		maxIdx++
	}
	if maxIdx != i {
		scores[i], scores[maxIdx] = maxScore, scores[i]
		out[i], out[maxIdx] = out[maxIdx], out[i]
	}
}

func (h *workerHistory) orderMoves(moves []Move, pos *Position) []Move {
	return h.orderMovesWithDepth(moves, 0, pos)
}

func (h *workerHistory) orderMovesWithDepth(moves []Move, depth int, pos *Position) []Move {
	return h.orderMovesWithDepthAndPrevious(moves, depth, h.GetLastMovePlayed(), pos)
}

func (h *workerHistory) orderMovesWithDepthAndTTMove(moves []Move, depth int, ttMove Move, ttHit bool, pos *Position) []Move {
	return h.orderMovesWithDepthPreviousAndTTMove(moves, depth, h.GetLastMovePlayed(), ttMove, ttHit, pos)
}

func (h *workerHistory) orderMovesWithDepthPreviousAndTTMove(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, pos *Position) []Move {
	return h.orderMovesSinglePass(moves, depth, previousMove, ttMove, ttHit, pos)
}

// Zero-allocation ordering into caller-provided buffer
// Returns number of moves written to out (equals len(moves))
func (h *workerHistory) orderMovesIntoBufferWithDepthPreviousAndTTMove(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, out []Move, pos *Position) int {
	return h.orderMovesSinglePassIntoBuffer(moves, depth, previousMove, ttMove, ttHit, out, pos)
}

func (h *workerHistory) orderMovesIntoBufferWithDepth(moves []Move, depth int, out []Move, pos *Position) int {
	return h.orderMovesIntoBufferWithDepthPreviousAndTTMove(moves, depth, h.GetLastMovePlayed(), EmptyMove, false, out, pos)
}

func (h *workerHistory) orderMovesWithDepthAndPrevious(moves []Move, depth int, previousMove Move, pos *Position) []Move {
	return h.orderMovesWithDepthPreviousAndTTMove(moves, depth, previousMove, EmptyMove, false, pos)
}

// Compatibility wrappers retain the package API and its single default heuristic
// lifetime. Search hot paths use their SearchInfo owner directly.
func correctionValue(stm Color, idx int) int {
	return defaultSearchEngine.worker.history.correctionValue(stm, idx)
}
func correctedStandPat(pos *Position) int {
	defaultSearchEngine.sessionMu.Lock()
	defer defaultSearchEngine.sessionMu.Unlock()
	generation := mustAcquireHCEModelUse()
	defer releaseHCEModelUse()
	evaluator := defaultSearchEngine.mustPreparePrimaryEvaluator(pos, generation)
	return defaultSearchEngine.worker.history.correctedStandPat(pos, evaluator)
}
func updatePawnCorrection(stm Color, idx, diff, depth int) {
	defaultSearchEngine.worker.history.updatePawnCorrection(stm, idx, diff, depth)
}
func maybeUpdatePawnCorrection(stm Color, idx, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool) {
	defaultSearchEngine.worker.history.maybeUpdatePawnCorrection(stm, idx, staticEval, bestScore, beta, depth, bestMove, inCheck)
}
func nonPawnCorrectionValue(stm Color, idx int) int {
	return defaultSearchEngine.worker.history.nonPawnCorrectionValue(stm, idx)
}
func updateNonPawnCorrection(stm Color, idx, diff, depth int) {
	defaultSearchEngine.worker.history.updateNonPawnCorrection(stm, idx, diff, depth)
}
func maybeUpdateNonPawnCorrection(stm Color, idx, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool) {
	defaultSearchEngine.worker.history.maybeUpdateNonPawnCorrection(stm, idx, staticEval, bestScore, beta, depth, bestMove, inCheck)
}
func minorCorrectionValue(stm Color, idx int) int {
	return defaultSearchEngine.worker.history.minorCorrectionValue(stm, idx)
}
func updateMinorCorrection(stm Color, idx, diff, depth int) {
	defaultSearchEngine.worker.history.updateMinorCorrection(stm, idx, diff, depth)
}
func maybeUpdateMinorCorrection(stm Color, idx, staticEval, bestScore, beta, depth int, bestMove Move, inCheck bool) {
	defaultSearchEngine.worker.history.maybeUpdateMinorCorrection(stm, idx, staticEval, bestScore, beta, depth, bestMove, inCheck)
}
func UpdateHistoryTable(move Move, prevMove Move, prev2 Move, depth int) {
	defaultSearchEngine.worker.history.UpdateHistoryTable(move, prevMove, prev2, depth)
}
func PenalizeHistoryTable(move Move, prevMove Move, prev2 Move, depth int) {
	defaultSearchEngine.worker.history.PenalizeHistoryTable(move, prevMove, prev2, depth)
}
func GetHistoryScore(move Move, prevMove Move, prev2 Move) int {
	return defaultSearchEngine.worker.history.GetHistoryScore(move, prevMove, prev2)
}
func captureHistoryScore(move Move) int {
	return defaultSearchEngine.worker.history.captureHistoryScore(move)
}
func UpdateCaptureHistory(move Move, depth int) {
	defaultSearchEngine.worker.history.UpdateCaptureHistory(move, depth)
}
func PenalizeCaptureHistory(move Move, depth int) {
	defaultSearchEngine.worker.history.PenalizeCaptureHistory(move, depth)
}
func ClearHistoryTable() { defaultSearchEngine.ClearHistoryTable() }
func UpdateKillerMoves(move Move, ply int) {
	defaultSearchEngine.worker.history.UpdateKillerMoves(move, ply)
}
func IsKillerMove(move Move, ply int) bool {
	return defaultSearchEngine.worker.history.IsKillerMove(move, ply)
}
func ClearKillerMoves() { defaultSearchEngine.ClearKillerMoves() }
func UpdateCounterMove(counterMove Move, previousMove Move) {
	defaultSearchEngine.worker.history.UpdateCounterMove(counterMove, previousMove)
}
func GetCounterMove(previousMove Move) Move {
	return defaultSearchEngine.worker.history.GetCounterMove(previousMove)
}
func IsCounterMove(move Move, previousMove Move) bool {
	return defaultSearchEngine.worker.history.IsCounterMove(move, previousMove)
}
func SetLastMovePlayed(move Move) { defaultSearchEngine.SetLastMovePlayed(move) }
func GetLastMovePlayed() Move     { return defaultSearchEngine.GetLastMovePlayed() }
func ClearCounterMoves()          { defaultSearchEngine.ClearCounterMoves() }
func orderMovesSinglePass(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, pos *Position) []Move {
	return defaultSearchEngine.worker.history.orderMovesSinglePass(moves, depth, previousMove, ttMove, ttHit, pos)
}
func orderMovesSinglePassIntoBuffer(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, out []Move, pos *Position) int {
	return defaultSearchEngine.worker.history.orderMovesSinglePassIntoBuffer(moves, depth, previousMove, ttMove, ttHit, out, pos)
}
func captureOrderScore(pos *Position, move Move) int {
	return defaultSearchEngine.worker.history.captureOrderScore(pos, move)
}
func scoreMovesIntoBuffer(moves []Move, depth int, previousMove Move, prev2 Move, ttMove Move, ttHit bool, out []Move, scores []int, pos *Position, lazySEE bool) (int, int) {
	return defaultSearchEngine.worker.history.scoreMovesIntoBuffer(moves, depth, previousMove, prev2, ttMove, ttHit, out, scores, pos, lazySEE)
}
func orderMoves(moves []Move, pos *Position) []Move {
	return defaultSearchEngine.worker.history.orderMoves(moves, pos)
}
func orderMovesWithDepth(moves []Move, depth int, pos *Position) []Move {
	return defaultSearchEngine.worker.history.orderMovesWithDepth(moves, depth, pos)
}
func orderMovesWithDepthAndTTMove(moves []Move, depth int, ttMove Move, ttHit bool, pos *Position) []Move {
	return defaultSearchEngine.worker.history.orderMovesWithDepthAndTTMove(moves, depth, ttMove, ttHit, pos)
}
func orderMovesWithDepthPreviousAndTTMove(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, pos *Position) []Move {
	return defaultSearchEngine.worker.history.orderMovesWithDepthPreviousAndTTMove(moves, depth, previousMove, ttMove, ttHit, pos)
}
func orderMovesIntoBufferWithDepthPreviousAndTTMove(moves []Move, depth int, previousMove Move, ttMove Move, ttHit bool, out []Move, pos *Position) int {
	return defaultSearchEngine.worker.history.orderMovesIntoBufferWithDepthPreviousAndTTMove(moves, depth, previousMove, ttMove, ttHit, out, pos)
}
func orderMovesIntoBufferWithDepth(moves []Move, depth int, out []Move, pos *Position) int {
	return defaultSearchEngine.worker.history.orderMovesIntoBufferWithDepth(moves, depth, out, pos)
}
func orderMovesWithDepthAndPrevious(moves []Move, depth int, previousMove Move, pos *Position) []Move {
	return defaultSearchEngine.worker.history.orderMovesWithDepthAndPrevious(moves, depth, previousMove, pos)
}
