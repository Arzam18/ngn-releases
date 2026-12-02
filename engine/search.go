package engine

import (
	"math"
	"math/bits"
)

const (
	INFINITY    = int(math.MaxInt32)
	MATE_VALUE  = 30000
	MATE_IN_MAX = MATE_VALUE - 1000
)

// Tunable search parameters. These are var, not const, so the SPSA driver and
// UCI `setoption` can override them at runtime (rebuild-free A/B); the literals
// below are the warm 24k-game SPSA endpoint verified on fe92ced/81215229
// against the previous compiled final14 defaults (session113 fixed1000 gate).
// TunableSearchParams below is the single source of truth tying each var to
// its UCI name, default and spin range.
var (
	iirV2                   = 0
	iirV2TTDepthOffset      = 1
	multiCut                = 0
	multiCutCutReduction    = 0
	multiCutTTReduction     = 0
	razor                   = 0
	razorMargin             = 350
	razorMaxDepth           = 2
	T1104ContPlies          = 0
	T1104Cuckoo             = 0
	T1104PriorBonus         = 0
	T1104CorrMore           = 0
	W2QChecks               = 0   // One layer of quiet checks at the qsearch horizon
	T1104LowPly             = 0   // Experimental near-root quiet ordering (default off)
	NULL_MOVE_R             = 4   // Null move reduction depth
	NULL_MOVE_MIN_DEPTH     = 2   // Minimum depth for null move pruning
	LMR_FULL_DEPTH          = 3   // Minimum depth for LMR
	T1104_LMR_FRACTIONAL    = 0   // Experimental fractional quiet reductions (default off)
	T1104_LMR_CAPTURES      = 0   // Experimental capture reductions (default off)
	T1104_LMR_DEEPER        = 0   // Optional adaptive verification depth
	LMR_MOVE_THRESHOLD      = 2   // Start reducing after this many moves
	FUTILITY_MARGIN         = 101 // Futility per-depth coefficient (margin = FUTILITY_MARGIN*(depth+improving), CG-grounded)
	FUTILITY_MAX_DEPTH      = 8   // Extended futility pruning depth (W1: was 3, CounterGo prunes quiets to depth 8)
	REVERSE_FUTILITY_MARGIN = 69  // Reverse futility margin
	DELTA_MARGIN            = 261 // Delta pruning margin in quiescence
	SINGULAR_DEPTH          = 8   // Minimum depth for singular extensions
	T1104_SINGULAR_DOUBLE   = 0   // Enable experimental multi-ply singular extensions
	SINGULAR_MARGIN         = 67  // Margin for singular move detection
	EXTENSION_BUDGET        = 29  // Max net extensions on a single root-to-leaf path (anti-explosion)
	ASP_INIT                = 18  // Aspiration initial half-window (cp); delta = ASP_INIT + |prevScore|/ASP_SCORE_DIV
	ASP_MULT                = 171 // Aspiration widening multiplier in percent (150 => x1.5 delta growth per fail)
)

var (
	tuneLMRBase                 = 0   // Hundredths of a ply
	tuneLMRDivisor              = 200 // Hundredths
	tuneHistoryLMRDivisor       = 2500
	tuneHistoryLMRCap           = 2
	tuneRFPMaxDepth             = 7
	tuneRFPImproving            = 1
	tuneFutilityImproving       = 1
	tuneLMPQuadratic            = 1
	tuneLMPNonImprovingDivisor  = 2
	tuneLMPMaxDepth             = 9
	tuneSEECaptureDepth         = 4
	tuneSEECaptureThreshold     = 100
	tuneSEEQuietDepth           = 4
	tuneSEEQuietSlope           = 80
	tuneHistoryPruneDepth       = 3
	tuneHistoryPruneThreshold   = 1000
	tuneHistoryPruneMoves       = 3
	tuneNullMoveDepthDivisor    = 600 // Hundredths
	tuneNullMoveOffset          = 1
	tuneIIRDepth                = 4
	tuneIIRPhase                = 8
	tuneIIDDepth                = 4
	tuneIIDReduction            = 2
	tuneSingularMarginDivisor   = 32
	tuneSingularTTDepthOffset   = 3
	tuneHistoryRateCap          = 400
	tuneHistoryRateScale        = 1
	tuneHistoryBonusCap         = 2048
	tunePawnCorrectionWeight    = 3
	tuneNonPawnCorrectionWeight = 3
	tuneMinorCorrectionWeight   = 3
	tuneSoftIncrementPercent    = 80
	tuneHardSoftMultiplier      = 4
	tuneHardBankPercent         = 30
	NodeCountOnce               = 0
	LateExt                     = 0
	CheckExtSEE                 = 0
	CastleOrder                 = 0
	ProbCutV2                   = 0
	QEvasionOrder               = 0
	FailSoft                    = 0
	CorrBoundGuard              = 0
	NNUERule50                  = 0
	EvalStackRaw                = 0
	TTRule50Guard               = 0
	QPVTTCut                    = 0
	QNoStalemate                = 0
	RepSnapshot                 = 0
)

var (
	lmrDepthPrune                = 0
	lmrCutNode                   = 0
	lmrTTCapture                 = 0
	lmrHistFrac                  = 0
	tuneLMRFutilityDepth         = 13
	tuneLMRFutilityHistDivisor   = 32
	tuneLMRHistoryPruneDepth     = 5
	tuneLMRHistoryPruneSlope     = 350
	tuneLMRQuietSEESlope         = 18
	tuneLMRCaptureSEESlope       = 60
	tuneLMRCaptureSEEHistDivisor = 32
)

// ASP_SCORE_DIV scales the aspiration init window by the previous score's
// magnitude. NGN chose 80 as a neutral round placeholder for later NGN tuning.
// Not a tunable — the two window
// knobs exposed to SPSA are ASP_INIT and ASP_MULT.
const ASP_SCORE_DIV = 80

// stoppedSearchScore is a throwaway value returned only while unwinding a stopped
// search. Every caller must check info.Stopped before using the returned score.
const stoppedSearchScore = 0

// TunableParam ties a runtime search parameter to its UCI spin-option metadata.
type TunableParam struct {
	Name          string
	Ptr           *int
	Def, Min, Max int
}

// TunableSearchParams is the registry of search params exposed as UCI spin
// options (advertised + applied in uci.go, and importable by the SPSA driver).
// Min/Max bound both the spin advertisement and SPSA exploration; Def is the
// shipped default (== the literal above).
var TunableSearchParams = []TunableParam{
	{"CorrBoundGuard", &CorrBoundGuard, 0, 0, 1},
	{"NNUERule50", &NNUERule50, 0, 0, 1},
	{"EvalStackRaw", &EvalStackRaw, 0, 0, 1},
	{"TTRule50Guard", &TTRule50Guard, 0, 0, 100},
	{"QPVTTCut", &QPVTTCut, 0, 0, 1},
	{"QNoStalemate", &QNoStalemate, 0, 0, 1},
	{"RepSnapshot", &RepSnapshot, 0, 0, 1},
	{"NodeCountOnce", &NodeCountOnce, 0, 0, 1},
	{"LateExt", &LateExt, 0, 0, 1},
	{"CheckExtSEE", &CheckExtSEE, 0, 0, 1},
	{"CastleOrder", &CastleOrder, 0, 0, 1},
	{"ProbCutV2", &ProbCutV2, 0, 0, 1},
	{"QEvasionOrder", &QEvasionOrder, 0, 0, 1},
	{"FailSoft", &FailSoft, 0, 0, 1},
	{"T1104ContPlies", &T1104ContPlies, 0, 0, 1},
	{"W2QCapture", &W2QCapture, 0, 0, 1},
	{"W2MaterialScale", &W2MaterialScale, 0, 0, 1},
	{"W2MaterialBase", &W2MaterialBase, nnueStartingMaterial, 0, 32240},
	{"W2MaterialDivisor", &W2MaterialDivisor, 2 * nnueStartingMaterial, 1, 40300},
	{"T1104Cuckoo", &T1104Cuckoo, 0, 0, 1},
	{"T1104CorrMore", &T1104CorrMore, 0, 0, 1},
	{"W2NullVerify", &W2NullVerify, 0, 0, 1},
	{"W2NullMargin", &W2NullMargin, 0, 0, 1},
	{"NMPAllNodes", &nmpAllNodes, 0, 0, 1},
	{"NMPSurplus", &nmpSurplus, 0, 0, 1},
	{"NMPSurplusDivisor", &nmpSurplusDivisor, 200, 50, 500},
	{"NMPSurplusCap", &nmpSurplusCap, 2, 0, 5},
	{"NMPVerifyDepth", &nmpVerifyDepth, 14, 8, 24},
	{"W2CorrMargin", &W2CorrMargin, 0, 0, 1},
	{"W2QChecks", &W2QChecks, 0, 0, 1},
	{"T1104LowPly", &T1104LowPly, 0, 0, 1},
	{"T1104PriorBonus", &T1104PriorBonus, 0, 0, 1},
	{"NullMoveR", &NULL_MOVE_R, 4, 2, 5},
	{"NullMoveMinDepth", &NULL_MOVE_MIN_DEPTH, 2, 1, 6},
	{"LMRFullDepth", &LMR_FULL_DEPTH, 3, 1, 6},
	{"T1104LMRDeeper", &T1104_LMR_DEEPER, 0, 0, 1},
	{"LMRMoveThreshold", &LMR_MOVE_THRESHOLD, 2, 1, 8},
	{"T1104LMRCaptures", &T1104_LMR_CAPTURES, 0, 0, 1},
	{"T1104LMRFractional", &T1104_LMR_FRACTIONAL, 0, 0, 1},
	{"LmrDepthPrune", &lmrDepthPrune, 0, 0, 1},
	{"LMRCutNode", &lmrCutNode, 0, 0, 3},
	{"LMRTTCapture", &lmrTTCapture, 0, 0, 1},
	{"LMRHistFrac", &lmrHistFrac, 0, 0, 1},
	{"LMRFutilityDepth", &tuneLMRFutilityDepth, 13, 1, 20},
	{"LMRFutilityHistDivisor", &tuneLMRFutilityHistDivisor, 32, 8, 128},
	{"LMRHistoryPruneDepth", &tuneLMRHistoryPruneDepth, 5, 1, 12},
	{"LMRHistoryPruneSlope", &tuneLMRHistoryPruneSlope, 350, 100, 1500},
	{"LMRQuietSEESlope", &tuneLMRQuietSEESlope, 18, 0, 100},
	{"LMRCaptureSEESlope", &tuneLMRCaptureSEESlope, 60, 0, 250},
	{"LMRCaptureSEEHistDivisor", &tuneLMRCaptureSEEHistDivisor, 32, 8, 128},
	{"FutilityMargin", &FUTILITY_MARGIN, 101, 50, 160},
	{"FutilityMaxDepth", &FUTILITY_MAX_DEPTH, 8, 1, 8},
	{"ReverseFutilityMargin", &REVERSE_FUTILITY_MARGIN, 69, 40, 300},
	{"DeltaMargin", &DELTA_MARGIN, 261, 0, 400},
	{"SingularDepth", &SINGULAR_DEPTH, 8, 4, 12},
	{"SingularMargin", &SINGULAR_MARGIN, 67, 16, 256},
	{"T1104SingularDouble", &T1104_SINGULAR_DOUBLE, 0, 0, 1},
	{"ExtensionBudget", &EXTENSION_BUDGET, 29, 4, 64},
	{"AspInit", &ASP_INIT, 18, 4, 40},
	{"AspMult", &ASP_MULT, 171, 110, 250},
	{"LMPBase", &LMP_BASE, 3, 2, 16},
	{"LMRBase", &tuneLMRBase, 0, 0, 300},
	{"LMRDivisor", &tuneLMRDivisor, 200, 100, 600},
	{"HistoryLMRDivisor", &tuneHistoryLMRDivisor, 2500, 500, 6000},
	{"HistoryLMRCap", &tuneHistoryLMRCap, 2, 1, 5},
	{"RFPMaxDepth", &tuneRFPMaxDepth, 7, 1, 12},
	{"RFPImproving", &tuneRFPImproving, 1, 0, 3},
	{"FutilityImproving", &tuneFutilityImproving, 1, 0, 3},
	{"LMPQuadratic", &tuneLMPQuadratic, 1, 1, 4},
	{"LMPNonImprovingDivisor", &tuneLMPNonImprovingDivisor, 2, 1, 5},
	{"LMPMaxDepth", &tuneLMPMaxDepth, 9, 2, 14},
	{"SEECaptureDepth", &tuneSEECaptureDepth, 4, 1, 8},
	{"SEECaptureThreshold", &tuneSEECaptureThreshold, 100, 0, 400},
	{"SEEQuietDepth", &tuneSEEQuietDepth, 4, 1, 8},
	{"SEEQuietSlope", &tuneSEEQuietSlope, 80, 0, 300},
	{"HistoryPruneDepth", &tuneHistoryPruneDepth, 3, 1, 8},
	{"HistoryPruneThreshold", &tuneHistoryPruneThreshold, 1000, 100, 4000},
	{"HistoryPruneMoves", &tuneHistoryPruneMoves, 3, 0, 10},
	{"NullMoveDepthDivisor", &tuneNullMoveDepthDivisor, 600, 100, 1200},
	{"NullMoveOffset", &tuneNullMoveOffset, 1, 0, 4},
	{"IIRDepth", &tuneIIRDepth, 4, 2, 10},
	{"IIRPhase", &tuneIIRPhase, 8, 0, 24},
	{"IIRv2", &iirV2, 0, 0, 1},
	{"IIRv2TTDepthOffset", &iirV2TTDepthOffset, 1, 0, 8},
	{"MultiCut", &multiCut, 0, 0, 1},
	{"MultiCutCutReduction", &multiCutCutReduction, 0, 0, 3},
	{"MultiCutTTReduction", &multiCutTTReduction, 0, 0, 3},
	{"Razor", &razor, 0, 0, 1},
	{"RazorMargin", &razorMargin, 350, 150, 650},
	{"RazorMaxDepth", &razorMaxDepth, 2, 1, 4},
	{"IIDDepth", &tuneIIDDepth, 4, 2, 10},
	{"IIDReduction", &tuneIIDReduction, 2, 1, 4},
	{"SingularMarginDivisor", &tuneSingularMarginDivisor, 32, 8, 96},
	{"SingularTTDepthOffset", &tuneSingularTTDepthOffset, 3, 0, 8},
	{"HistoryRateCap", &tuneHistoryRateCap, 400, 64, 512},
	{"HistoryRateScale", &tuneHistoryRateScale, 1, 1, 4},
	{"HistoryBonusCap", &tuneHistoryBonusCap, 2048, 512, 8192},
	{"PawnCorrectionWeight", &tunePawnCorrectionWeight, 3, 0, 10},
	{"NonPawnCorrectionWeight", &tuneNonPawnCorrectionWeight, 3, 0, 10},
	{"MinorCorrectionWeight", &tuneMinorCorrectionWeight, 3, 0, 10},
	{"SoftIncrementPercent", &tuneSoftIncrementPercent, 80, 0, 150},
	{"HardSoftMultiplier", &tuneHardSoftMultiplier, 4, 1, 8},
	{"HardBankPercent", &tuneHardBankPercent, 30, 1, 100},
}

// singularExtension counts plies added to the normal child depth. The extra
// margins are provisional centipawn thresholds, pending the fixed-node gate.
func singularExtension(score, beta int, isPV bool) int {
	if score >= beta {
		return 0
	}
	ext := 1
	if T1104_SINGULAR_DOUBLE != 0 && score < beta-32 {
		ext = 2
		if !isPV && score < beta-96 {
			ext = 3
		}
	}
	return ext
}

// lmrVerificationDepth adjusts a reduced move's verification using its scout
// score. Strong improvements earn a ply; marginal alpha raises save one.
// The extra ply must obey the same cumulative extension limit as other moves.
func lmrVerificationDepth(nextDepth, depth, ply, rootDepth, score, bestScore, alpha int) int {
	if T1104_LMR_DEEPER == 0 {
		return nextDepth
	}
	if score > bestScore+20+2*depth {
		if nextDepth+1 <= rootDepth-(ply+1)+EXTENSION_BUDGET && nextDepth+1 <= depth+1 {
			return nextDepth + 1
		}
	} else if score <= alpha+20 && nextDepth > 0 {
		return nextDepth - 1
	}
	return nextDepth
}

// Late Move Pruning thresholds, indexed [improving][depth] (S4, W11). Follows
// CounterGo's convergent class curve: improving = 5+depth², not-improving = that
// halved (prune ~2x sooner when our static eval isn't improving vs two plies ago).
// Re-bracketed from the prior hand-tuned schedule, which over-pruned at d5-7
// (was 38 vs CG's 54 at improving d7), then extended to d8 (guard is depth<9) to
// match CounterGo's depth-8 leaf-pruning range. Depth 0 is unused (the LMP guard
// requires depth > 0).
// T8b: the table above was already EXACTLY (LMP_BASE+depth²)/2 and LMP_BASE+depth²
// with base 5 — its own comment said so, and all 16 entries reproduce exactly. It is
// therefore computed inline from the tunable base rather than kept as a frozen
// literal, which exposes it to SPSA without changing a single threshold at the
// default. Kept as a var (not const) so the UCI/SPSA path can write through it.
var LMP_BASE = 3

// lmpThresholdFor returns the late-move-pruning move count for a depth, matching
// the historical table exactly at LMP_BASE == 5 (integer division intended).
func lmpThresholdFor(depth int, improving bool) int {
	t := LMP_BASE + tuneLMPQuadratic*depth*depth
	if !improving {
		t /= tuneLMPNonImprovingDivisor
	}
	return t
}

// SearchToggles enables/disables individual pruning & reduction techniques for
// the correctness-ablation harness (TestPruningAblation). All default ON, so
// normal play is unchanged; the test flips one OFF at a time — a technique whose
// removal makes the engine solve MORE tactics is over-pruning real refutations
// (a bug), not just trading accuracy for speed.
var SearchToggles = struct {
	NullMove  bool
	Futility  bool
	RFP       bool
	Probcut   bool
	LMP       bool
	SEEPrune  bool
	LMR       bool
	HistPrune bool
	IID       bool
	Singular  bool
}{true, true, true, true, true, true, true, true, true, true}

// lmrTable[depth][legalTried] precomputes the Stockfish-style log-based LMR
// base reduction: floor(log(depth) * log(legalTried) / 2). Smoother gradient
// than the prior piecewise tiers (legalTried thresholds at 6/12 plus a
// depth>6 bump), and reduces less at typical mid-depth/mid-moveNum nodes
// where discrete +1 jumps tended to over-bite. PV/non-PV split, history,
// killer adjustments, and the depth cap remain on top.
var lmrTable [64][64]int

const lmrPly = 1024

var lmrFractionalTable [64][64]int

func init() { rebuildLMRTable() }

func rebuildLMRTable() {
	for d := 1; d < 64; d++ {
		for m := 1; m < 64; m++ {
			base := float64(tuneLMRBase)/100 + math.Log(float64(d))*math.Log(float64(m))/(float64(tuneLMRDivisor)/100)
			lmrTable[d][m] = int(base)
			lmrFractionalTable[d][m] = int(base * lmrPly)
		}
	}
}

// scoreToTT converts a search score to a value safe to store in the TT, with
// mate scores adjusted to be node-relative ("mate-distance-from-this-node")
// rather than root-relative. Without this, a TT hit retrieved at a different
// ply via the same hash would report the wrong distance to mate.
func scoreToTT(score, ply int) int16 {
	if score >= MATE_IN_MAX {
		return int16(score + ply)
	}
	if score <= -MATE_IN_MAX {
		return int16(score - ply)
	}
	return int16(score)
}

// scoreFromTT inverts scoreToTT: takes a node-relative TT score and returns a
// root-relative score for the current node's ply.
func scoreFromTT(score int16, ply int) int {
	s := int(score)
	if s >= MATE_IN_MAX {
		return s - ply
	}
	if s <= -MATE_IN_MAX {
		return s + ply
	}
	return s
}

func failHighScore(score, beta int) int {
	if FailSoft != 0 {
		return score
	}
	return beta
}

// A reduced ProbCut result supports a cutoff, but cannot certify a mate distance.
func probcutNonMateScore(score, probcutBeta int) int {
	if abs(score) >= MATE_IN_MAX {
		return probcutBeta
	}
	return score
}

func probcutCutoffScore(score, probcutBeta, beta int) int {
	return failHighScore(probcutNonMateScore(score, probcutBeta), beta)
}

// seeNonLosingByMVV reports that a capture is provably non-losing (SEE >= 0)
// from material values alone: capturing a piece worth at least as much as the
// mover can never lose material, since the worst case is the immediate recapture
// (net = captured - mover >= 0) and SEE never continues an exchange that worsens
// the result. Used to short-circuit the full SEE swap at sites that only test the
// sign of SEE against a non-positive threshold (probcut, bad-capture pruning,
// qsearch losing-capture pruning) — node-identical, since for these moves the full
// SEE would return >= 0 and never trip those tests. Promotions and en passant are
// excluded (the mover changes value / the captured square differs), so they fall
// through to the exact computation.
func seeNonLosingByMVV(move Move) bool {
	return !move.IsEnPassant() && move.PromoType() == NoType &&
		move.CapturedPiece().seeWeight() >= move.MovingPiece().seeWeight()
}

// quietLMRReduction returns the final quiet reduction, including its cap.
func quietLMRReduction(depth, legalTried int, isPV, improving bool, histScore int, nodeTTPv, killer bool, extra int) int {
	d, m := depth, legalTried
	if d > 63 {
		d = 63
	}
	if m > 63 {
		m = 63
	}
	r := lmrTable[d][m] + extra
	if !isPV {
		r++
	}
	if !improving {
		r++
	}
	if h1NormalizedLMRConsumer {
		r += h1NormalizedLMRTerm(histScore)
	} else if histScore < -500 {
		r++
	} else if histScore > 1000 {
		r--
	}
	if r < 0 {
		r = 0
	}
	if nodeTTPv {
		r--
		if r < 0 {
			r = 0
		}
	}
	if killer {
		r--
		if r < 0 {
			r = 0
		}
	}
	if r >= depth-1 {
		r = depth - 2
	}
	if r < 0 {
		r = 0
	}
	return r
}

// quietLMRFractionalReduction applies the fractional-LMR / combined-history
// idea using NGN's own log table and history scale. GetHistoryScore supplies
// statScore = main + continuation + follow-up, with absent ancestors omitted.
// Keep the table and every adjustment in 1/1024 ply until the final nearest-ply
// rounding; in particular, do not quantize history to h1NormalizedLMRTerm.
func quietLMRFractionalReduction(depth, legalTried int, isPV, improving bool, statScore int, nodeTTPv, killer bool, extra int) int {
	d, m := min(depth, 63), min(legalTried, 63)
	r := lmrFractionalTable[d][m] + extra*lmrPly
	if !isPV {
		r += lmrPly
	}
	if !improving {
		r += lmrPly
	}
	if nodeTTPv {
		r -= lmrPly
	}
	if killer {
		r -= lmrPly
	}
	stat := statScore * lmrPly / tuneHistoryLMRDivisor
	stat = max(-tuneHistoryLMRCap*lmrPly, min(stat, tuneHistoryLMRCap*lmrPly))
	r -= stat
	r = max(0, min(r, max(0, depth-2)*lmrPly))
	return (r + lmrPly/2) / lmrPly
}

// quietMoveReduction is shared by the move-loop pruning estimate and the scout.
func quietMoveReduction(depth, moveNumber int, isPV, improving bool, history int, nodeTTPv, killer bool, extra int, cutNode bool) int {
	if T1104_LMR_FRACTIONAL != 0 || lmrHistFrac != 0 {
		if T1104_LMR_FRACTIONAL != 0 && cutNode {
			extra++
		}
		return quietLMRFractionalReduction(depth, moveNumber, isPV, improving, history, nodeTTPv, killer, extra)
	}
	return quietLMRReduction(depth, moveNumber, isPV, improving, history, nodeTTPv, killer, extra)
}

// lmrCaptureReduction stays below even the least-reduced eligible quiet at
// this node. If that quiet is not reduced, the capture is not reduced either.
func lmrCaptureReduction(pos *Position, move Move, history, depth, legalTried int, isPV, improving, nodeTTPv bool, cutExtra int) int {
	if T1104_LMR_CAPTURES == 0 || !move.IsCapture() || history >= 0 ||
		!SearchToggles.LMR || depth < LMR_FULL_DEPTH || legalTried <= LMR_MOVE_THRESHOLD {
		return 0
	}
	if isPV && staticExchangeEvaluation(pos, move) > 0 {
		return 0
	}
	// Maximum history bonus and killer status give the smallest quiet reduction.
	r := quietLMRReduction(depth, legalTried, isPV, improving, 100000, nodeTTPv, true, cutExtra) - 1
	if r < 0 {
		return 0
	}
	return r
}

// Static Exchange Evaluation (SEE) implementation
// Returns the material balance after a series of exchanges on the target square
func staticExchangeEvaluation(pos *Position, move Move) int {
	// Castling is a king move with no exchange — SEE is meaningless and the king's
	// infinite weight would poison the swap. Quiet (non-capture) moves DO flow
	// through: gain[0] = 0 (nothing captured) and the swap then evaluates whether
	// the moving piece survives on its destination square. This is what quiet-move
	// SEE pruning reads.
	if move.IsCastle() {
		return 0
	}

	from := move.Source()
	to := move.Destination()
	targetSquare := to

	// Get the initial captured piece value
	capturedValue := move.CapturedPiece().seeWeight()

	// Pawn/knight/king attackers are occupancy-independent (their attack patterns
	// can't be blocked or revealed), so derive them once and re-mask by occupancy
	// each swap step instead of rebuilding them in getAttackersAfterMove.
	nonSlider := seeNonSliderAttackers(pos, targetSquare)

	movingPiece := move.MovingPiece()

	// Initialize the exchange - use stack array to avoid allocation
	var gain [32]int // Exchange gains on stack
	depth := 0
	color := movingPiece.Color().Other() // Side to move after initial capture
	occupied := pos.Board.WhiteOccupancy() | pos.Board.BlackOccupancy()
	occupied &^= SquareMask[int(from)] // mover left its square -> reveals x-ray attackers behind it
	if move.IsEnPassant() {
		// The exchange stays on the destination; only the captured pawn's
		// original square is removed from occupancy.
		capturedSquare := int(to) - 8
		if movingPiece.Color() == Black {
			capturedSquare = int(to) + 8
		}
		occupied &^= SquareMask[capturedSquare]
	}
	occupied |= SquareMask[int(to)]
	// Even the first recapture must see sliders exposed by the initial move.
	attackers := getAttackersAfterMove(pos, nonSlider, occupied, targetSquare)

	// gain[0] is the value of the piece initially captured. pieceOnSquare tracks
	// the value of whatever piece now stands on the target square (initially the
	// moving piece) -- that is what the NEXT recapture wins. For a promotion-
	// capture the pawn becomes the promoted piece, both for the material gain and
	// as the piece now standing on the square.
	gain[depth] = int(capturedValue)
	pieceOnSquare := int(movingPiece.seeWeight())
	if move.PromoType() != NoType {
		promoPiece := GetPiece(move.PromoType(), movingPiece.Color())
		gain[depth] += int(promoPiece.seeWeight()) - 100 // 100 = pawn seeWeight
		pieceOnSquare = int(promoPiece.seeWeight())
	}

	for {
		depth++
		if depth >= 32 {
			break // Prevent overflow of the gain array
		}

		// Find the least valuable attacker for the current side
		attackerSquare, attackerPiece := findLeastValuableAttacker(pos, attackers, color)
		if attackerSquare == NoSquare {
			break // No more attackers; last valid swap entry is gain[depth-1]
		}

		// Remove this attacker from the occupied bitboard
		occupied &^= SquareMask[int(attackerSquare)]

		// Update attackers (reveal sliders that were behind the moved attacker)
		attackers = getAttackersAfterMove(pos, nonSlider, occupied, targetSquare)

		// This recapture wins the piece currently standing on the square; the
		// recapturing piece then becomes the piece on the square for the next ply.
		gain[depth] = pieceOnSquare - gain[depth-1]
		pieceOnSquare = int(attackerPiece.seeWeight())

		// Switch sides
		color = color.Other()
	}

	// Negamax the swap list backward over the valid entries [0 .. depth-1]. Each
	// side, working back, declines a recapture that would leave it worse off.
	for depth--; depth > 0; depth-- {
		if gain[depth-1] > -gain[depth] {
			gain[depth-1] = -gain[depth]
		}
	}

	return gain[0]
}

// getAttackers returns a bitboard of all pieces attacking the given square
func getAttackers(pos *Position, square Square) uint64 {
	attackers := uint64(0)

	// Pawn attacks
	whitePawns := pos.Board.PieceOccupancy(WhitePawn)
	blackPawns := pos.Board.PieceOccupancy(BlackPawn)

	// White pawn attacks. A white pawn attacking `square` sits one rank below it:
	// at square-9 (its file one LEFT of the target, valid when target file > A) or
	// square-7 (one file RIGHT, valid when target file < H). The file guards must
	// pair with the matching offset or SEE misses edge-file recapturers and invents
	// wrap-around attackers (off-by-file bug fixed 2026-05-30).
	if square.Rank() > Rank1 {
		if square.File() > FileA {
			attackSq := int(square) - 9
			if attackSq >= 0 && attackSq < 64 {
				attackers |= (whitePawns & SquareMask[attackSq])
			}
		}
		if square.File() < FileH {
			attackSq := int(square) - 7
			if attackSq >= 0 && attackSq < 64 {
				attackers |= (whitePawns & SquareMask[attackSq])
			}
		}
	}

	// Black pawn attacks. A black pawn attacking `square` sits one rank above it:
	// at square+7 (file one LEFT, valid when target file > A) or square+9 (one file
	// RIGHT, valid when target file < H).
	if square.Rank() < Rank8 {
		if square.File() > FileA {
			attackSq := int(square) + 7
			if attackSq >= 0 && attackSq < 64 {
				attackers |= (blackPawns & SquareMask[attackSq])
			}
		}
		if square.File() < FileH {
			attackSq := int(square) + 9
			if attackSq >= 0 && attackSq < 64 {
				attackers |= (blackPawns & SquareMask[attackSq])
			}
		}
	}

	// Knight attacks
	whiteKnights := pos.Board.PieceOccupancy(WhiteKnight)
	blackKnights := pos.Board.PieceOccupancy(BlackKnight)
	knightAttacks := KnightAttacks[square]
	attackers |= (whiteKnights | blackKnights) & knightAttacks

	// King attacks
	whiteKing := pos.Board.PieceOccupancy(WhiteKing)
	blackKing := pos.Board.PieceOccupancy(BlackKing)
	kingAttacks := KingAttacks[square]
	attackers |= (whiteKing | blackKing) & kingAttacks

	// Bishop/Queen diagonal attacks
	whiteBishops := pos.Board.PieceOccupancy(WhiteBishop)
	blackBishops := pos.Board.PieceOccupancy(BlackBishop)
	whiteQueens := pos.Board.PieceOccupancy(WhiteQueen)
	blackQueens := pos.Board.PieceOccupancy(BlackQueen)

	diagonalAttackers := whiteBishops | blackBishops | whiteQueens | blackQueens
	attackers |= diagonalAttackers & seeGetBishopAttacks(square, pos.Board.WhiteOccupancy()|pos.Board.BlackOccupancy())

	// Rook/Queen straight attacks
	whiteRooks := pos.Board.PieceOccupancy(WhiteRook)
	blackRooks := pos.Board.PieceOccupancy(BlackRook)

	straightAttackers := whiteRooks | blackRooks | whiteQueens | blackQueens
	attackers |= straightAttackers & seeGetRookAttacks(square, pos.Board.WhiteOccupancy()|pos.Board.BlackOccupancy())

	return attackers
}

// seeGetBishopAttacks returns squares attacked by bishops/queens on diagonals
// Uses magic bitboards for O(1) lookup
func seeGetBishopAttacks(square Square, occupied uint64) uint64 {
	return GetBishopAttacks(int(square), occupied)
}

// seeGetRookAttacks returns squares attacked by rooks/queens on ranks/files
// Uses magic bitboards for O(1) lookup
func seeGetRookAttacks(square Square, occupied uint64) uint64 {
	return GetRookAttacks(int(square), occupied)
}

// findLeastValuableAttacker finds the least valuable piece attacking the square.
// The `attackers` bitboard is already the EXACT set of pieces attacking `square`
// under the current `occupied` (getAttackers / getAttackersAfterMove filter each
// piece through its attack pattern against this same occupancy), so any member of
// a piece-type's slice is a genuine attacker — no per-candidate re-verification is
// needed. (Removing a used attacker only UNBLOCKS slider lines, so a set member can
// never stop attacking; the recompute keeps the set exact.) Dropping the old
// canPieceAttackSquare call removes 1-2 redundant magic lookups per swap step.
func findLeastValuableAttacker(pos *Position, attackers uint64, color Color) (Square, Piece) {
	// Try attackers cheapest-first: Pawn, Knight, Bishop, Rook, Queen, King — exactly the
	// PieceType order (Pawn=1..King=6). Enemy pieces are the White constants plus a color
	// offset, so hoist the offset instead of a per-call slice literal + per-iteration GetPiece.
	var base Piece
	if color == Black {
		base = 6
	}
	for pt := Pawn; pt <= King; pt++ {
		piece := Piece(pt) + base
		pieceBB := pos.Board.PieceOccupancy(piece) & attackers
		if pieceBB != 0 {
			return Square(bits.TrailingZeros64(pieceBB)), piece
		}
	}

	return NoSquare, NoPiece
}

// seeNonSliderAttackers returns the raw (occupancy-independent) set of pawn,
// knight and king attackers of targetSquare. Pawn/knight/king attack PATTERNS
// don't depend on occupancy — removing pieces during the SEE swap can never block
// or reveal one — so this set is computed ONCE per SEE call and re-masked by the
// current occupancy each swap step (getAttackersAfterMove), instead of re-deriving
// the file-guard branches and pattern ANDs every iteration.
func seeNonSliderAttackers(pos *Position, targetSquare Square) uint64 {
	nonSlider := uint64(0)

	// Pawn attacks (file guards paired with the matching offset — see getAttackers).
	whitePawns := pos.Board.PieceOccupancy(WhitePawn)
	blackPawns := pos.Board.PieceOccupancy(BlackPawn)
	if targetSquare.Rank() > Rank1 {
		if targetSquare.File() > FileA {
			nonSlider |= whitePawns & SquareMask[int(targetSquare)-9]
		}
		if targetSquare.File() < FileH {
			nonSlider |= whitePawns & SquareMask[int(targetSquare)-7]
		}
	}
	if targetSquare.Rank() < Rank8 {
		if targetSquare.File() > FileA {
			nonSlider |= blackPawns & SquareMask[int(targetSquare)+7]
		}
		if targetSquare.File() < FileH {
			nonSlider |= blackPawns & SquareMask[int(targetSquare)+9]
		}
	}

	// Knight + king attacks (occupancy-independent patterns).
	nonSlider |= (pos.Board.PieceOccupancy(WhiteKnight) | pos.Board.PieceOccupancy(BlackKnight)) & KnightAttacks[targetSquare]
	nonSlider |= (pos.Board.PieceOccupancy(WhiteKing) | pos.Board.PieceOccupancy(BlackKing)) & KingAttacks[targetSquare]
	return nonSlider
}

// getAttackersAfterMove returns the attacker set of targetSquare under the updated
// occupancy. The non-slider attackers (nonSlider, precomputed once) only need
// re-masking by occupied; only the sliders are recomputed, since removing the used
// attacker can reveal x-ray bishops/rooks/queens behind it. Bit-identical to a full
// rebuild but skips re-deriving the occupancy-independent pawn/knight/king masks.
func getAttackersAfterMove(pos *Position, nonSlider uint64, occupied uint64, targetSquare Square) uint64 {
	tempAttackers := nonSlider & occupied

	// Bishop/Queen diagonal attacks
	whiteBishops := pos.Board.PieceOccupancy(WhiteBishop) & occupied
	blackBishops := pos.Board.PieceOccupancy(BlackBishop) & occupied
	whiteQueens := pos.Board.PieceOccupancy(WhiteQueen) & occupied
	blackQueens := pos.Board.PieceOccupancy(BlackQueen) & occupied

	diagonalAttackers := whiteBishops | blackBishops | whiteQueens | blackQueens
	tempAttackers |= diagonalAttackers & seeGetBishopAttacks(targetSquare, occupied)

	// Rook/Queen straight attacks
	whiteRooks := pos.Board.PieceOccupancy(WhiteRook) & occupied
	blackRooks := pos.Board.PieceOccupancy(BlackRook) & occupied

	straightAttackers := whiteRooks | blackRooks | whiteQueens | blackQueens
	tempAttackers |= straightAttackers & seeGetRookAttacks(targetSquare, occupied)

	return tempAttackers
}

// Search debug logging removed for production

// searchFrame holds one alphaBetaPV invocation's move buffers, reused across the search
// via a recursion-frame pool (SearchInfo.Frames) instead of being stack-allocated and
// heap-escaping per node — cuts search allocations ~75% (docs/10 T1). Indexed by a
// recursion-FRAME counter, NOT ply: IID and singular verification re-enter at the same
// ply, so a ply-indexed buffer would clobber a live parent (docs/09 J3).
type searchFrame struct {
	moveBuffer             [256]Move              // raw pseudo-legal generation target (transient: gen -> order)
	scores                 [256]int               // ordering scores, parallel to ordered, for incremental selection
	quiets                 [64]Move               // quiet moves tried (history penalties on a cutoff)
	captures               [64]Move               // captures tried (capture-history penalties)
	completedHistoryQuiets h1CompletedQuietBuffer // completed quiet candidates for policy-11 learning
}

// searchFramePoolSize bounds the reusable frame pool; a recursion depth beyond it falls
// back to a stack-allocated frame (still correct, just not allocation-free). Sized well
// above MaximumDepth(100) + extensions + same-ply re-entrant (IID/singular) restacking.
const searchFramePoolSize = 256

type SearchInfo struct {
	Nodes            uint64
	EffectiveThreads int
	Depth            int
	SelDepth         int // Maximum ply reached including quiescence
	RootDepth        int // Depth of the current ID iteration; the reference for the per-path extension budget
	BestMove         Move
	BestScore        int
	Stopped          bool
	TimeManager      *TimeManager
	PV               [MaximumDepth]Move // Principal variation array
	PVLength         int                // Length of current PV
	Hashfull         int                // Permille occupancy sampled with the completed PV

	// Static eval per ply (white-to-move perspective of the node) for the
	// improving heuristic; indexed by ply like PV.
	StaticEvalStack [MaximumDepth]int
	// Keep the other eval policy on the same path for the improving counter.
	alternateEvalStack [MaximumDepth]int

	// Non-nil when the search uses a private snapshot of repeated game hashes.
	gameRepetitions map[uint64]struct{}

	// Move made at each ply on the current search path (EmptyMove for a null
	// move); indexed like StaticEvalStack. A node at ply p reads [p-2] as its
	// side's previous move for the follow-up history; only live-ancestor slots
	// are ever read, so no restore on unwind is needed.
	MoveStack [MaximumDepth]Move

	// TT move used by each live parent's move loop. The separate root loops
	// do not order by a TT move and leave slot zero empty. Only used when
	// prior-move learning is enabled; a child's TT move is a different context.
	priorBonusTTStack [MaximumDepth]Move

	// Zero-allocation buffers passed through recursion
	MoveBuffer    *[256]Move // For move generation
	CaptureBuffer *[64]Move  // For capture generation
	OrderedBuffer *[256]Move // For move ordering
	SEEGains      *[32]int   // For SEE evaluation

	// Pruning and search efficiency statistics
	FutilityPrunes       uint64 // Moves pruned by futility pruning
	NullMoveCutoffs      uint64 // Beta cutoffs from null move pruning
	NullVerifySearches   uint64 // Deep null fail-highs checked on the real position
	NullVerifyCutoffs    uint64 // Verified deep null cutoffs
	NullVerifyFailLows   uint64 // Rejected null cutoffs; ordinary move search resumes
	LMRCaptureReductions uint64 // Capture reductions applied by the experimental option
	LMRReductions        uint64 // Moves reduced by Late Move Reduction
	NullWindowScouts     uint64 // Non-first moves searched with a null window (re-search denominator)
	LMRReSearches        uint64 // Reduced fail-highs re-searched at full depth (LMR verification churn)
	PVReSearches         uint64 // PV nodes re-searched with the full window after a null-window fail-high
	LMPPrunes            uint64 // Moves pruned by Late Move Pruning
	ProbcutPrunes        uint64 // Positions pruned by Probcut
	SEEQuietPrunes       uint64 // Quiet moves pruned by SEE (soft hangs)
	TTProbes             uint64 // Transposition table probes (denominator for hit/cutoff rate)
	TTHits               uint64 // Transposition table hits
	TTCutoffs            uint64 // Beta cutoffs from TT
	BetaCutoffs          uint64 // Total beta cutoffs
	FirstMoveCutoffs     uint64 // Beta cutoffs on the first legal move tried (move-ordering quality)
	QNodes               uint64 // Quiescence search nodes
	QSearchTTStores      uint64 // Quiescence results written to the TT (S3)
	CheckExtensions      uint64 // Check extensions credited before depth clamps
	SingularExtensions   uint64 // Singular extensions applied
	RecaptureExtensions  uint64 // Recapture extensions applied
	PassedPawnExtensions uint64 // Passed pawn extensions applied

	// Comparative accounting for the debug dump.
	ExtensionPlies        uint64 // Extension plies credited before clamps and move selection
	AppliedExtensionPlies uint64 // Deepest extension carried into a search for each move
	LegacyNodes           uint64 // Legacy count sites reached in this run
	LegalChildren         uint64 // Legal moves admitted to the search
	ChildPositionsEntered uint64 // First recursive entries for those moves

	CorrectionUpdates    [LowerBound + 1][2]uint64 // By bound, then down/up; one event per node update.
	CorrectionSuppressed uint64
	ImprovingDifferences uint64
	QStalemateProbes     uint64
	QStalemates          uint64

	// EBF-attribution diagnostics (docs/11 §3). Plain per-search counters,
	// incremented unconditionally, NEVER read by search decisions — node counts
	// are identical with or without them (nodecheck is the implementation gate).
	// Reported once after bestmove via the `debug on` sd_* dump in uci.go.
	MoveLoopNodes  uint64    // Nodes that reach the move loop (ordering denominator)
	TTMoveListed   uint64    // Move-loop nodes where a hash move was available to ordering
	CutIdxHist     [5]uint64 // Beta cutoffs bucketed by legalTried: 1, 2, 3, 4-7, 8+
	CutTriedSum    uint64    // Sum of legalTried at beta cutoffs (mean cut index; b_cut numerator)
	BcutBand       [4]uint64 // Beta cutoffs by remaining-depth band: 1-2, 3-5, 6-9, 10+
	FmcBand        [4]uint64 // First-move cutoffs by the same depth bands
	CutByTT        uint64    // Cutoff move classes (scoring-time data only; killer/counter
	CutByCapture   uint64    // labels are approximate — tables mutate during child searches)
	CutByPromo     uint64
	CutByKiller    uint64
	CutByCounter   uint64
	CutByQuietHist uint64
	CutMissByClass [6][3]uint64 // Non-first beta cutoffs (ordering misses) by [class][band];
	//                                  class 0..5 = TT/capture/promo/killer/counter/quiet-hist,
	//                                  band 0..2 = the cut landed on move 2 / move 3 / move 4+.
	RFPPrunes           uint64 // Reverse-futility returns (was uncounted)
	NullMoveTries       uint64 // Null-move attempts (failed nulls are pure overhead)
	SEECapPrunes        uint64 // Captures pruned by SEE in the move loop (was uncounted)
	HistPrunes          uint64 // Quiets pruned by history score (was uncounted)
	AllNodes            uint64 // Completed move loops storing UpperBound (all-nodes)
	PVNodesExact        uint64 // Completed move loops storing Exact
	AllTriedSum         uint64 // Sum of legalTried at all-nodes (b_all = AllTriedSum/AllNodes)
	LMRPliesSum         uint64 // Total reduction plies (mean = LMRPliesSum/LMRReductions)
	QDepthCapHits       uint64 // qsearch qDepth>=6 truncations to raw static eval (A4 soundness)
	QTTProbes           uint64 // qsearch TT probes
	QTTHits             uint64 // qsearch TT hits (any bound)
	QTTCutoffs          uint64 // qsearch TT returns
	QStandPatCuts       uint64 // qsearch stand-pat beta cutoffs
	QDeltaPrunes        uint64 // qsearch delta prunes
	QSEEPrunes          uint64 // qsearch SEE prunes
	QChecksAdmitted     uint64 // Legal quiet non-promotion checks appended at qDepth 0
	QChecksSearched     uint64 // Admitted checks actually searched before a cutoff
	QBetaCutoffs        uint64 // qsearch beta cutoffs in the capture/evasion loops
	AspFailLows         uint64 // Aspiration fail-lows (each costs a full-width re-iteration)
	AspFailHighs        uint64 // Aspiration fail-highs
	AspAbandoned        uint64 // Iterations discarded after exhausting widening attempts
	RootBestMoveChanges uint64 // Root best-move changes across completed iterations
	IIDSearches         uint64 // Internal iterative deepening searches run
	IIRReductions       uint64 // Internal iterative reductions applied
	SingularTries       uint64 // Singular verification searches run (success ctr exists)
	ExtBudgetClamps     uint64 // Paths clamped by the extension budget (explosion lines)

	// Private to this worker's SearchInfo; inherited by all recursive calls.
	nullVerification bool
	// Optional deterministic test seam for null-child and verification searches.
	nullSearch func(*Position, int, int, int, int, bool, bool, bool, *SearchInfo) int
	// Optional observer of the actual non-first scout depth in tests.
	scoutDepthObserver func(move Move, ply, tried, depth int, isPV, givesCheck bool)
	pendingChild       bool
	lastTimedNodes     uint64

	ExcludedMove Move // Move to exclude during singular search
	ExcludedPly  int  // ply at which ExcludedMove applies (the singular verification root)

	// Repetition detection during search
	RepStack    [512]uint64 // Stack of Zobrist hashes on current search path
	RepStackLen int         // Current depth in repetition stack
	cuckooStart int         // First ancestor after the most recent null move

	// maxNodes snapshots the `go nodes` budget at search start — it is constant for
	// the whole search, so the per-node check reads a plain field instead of paying
	// an atomic load at every main and qsearch node.
	control  *SearchControl
	maxNodes uint64
	// history is the persistent heuristic owner supplied by the SearchEngine.
	// It is explicit on every production entry path and never falls back to a global.
	history   *workerHistory
	evaluator *workerEvaluator
	tt        *Cache

	nodePublisher      *searchNodePublisher
	lastPublishedNodes uint64

	// Reusable per-invocation move buffers (docs/10 T1). Frames is allocated once per
	// search; FrameDepth counts the active buffer leases. A same-ply re-search
	// gets a distinct slot whenever its caller already has live buffers.
	Frames     []searchFrame
	FrameDepth int
}

func (info *SearchInfo) observeTermination(reason searchTerminationReason) {
	if info == nil || info.TimeManager == nil {
		return
	}
	info.TimeManager.observeControlTermination(reason, info.RootDepth)
}

func (info *SearchInfo) nodeCapReached() bool {
	return info.maxNodes != 0 && info.Nodes >= info.maxNodes
}

func (info *SearchInfo) requestNodeCapStop() {
	info.observeTermination(searchTerminationNodeCap)
	info.control.RequestStop()
}

// shouldStopForControl lets a pre-existing stop request take precedence over
// the node cap and records the cause before setting the shared stop bit.
func (info *SearchInfo) shouldStopForControl(checkNodeCap bool) bool {
	if info.control.StopRequested() {
		info.observeTermination(searchTerminationExternalStop)
		return true
	}
	if checkNodeCap && info.nodeCapReached() {
		info.requestNodeCapStop()
		return true
	}
	return false
}

// countNode charges one node if the budget allows it. Legacy accounting stops
// as soon as it reaches the cap. With NodeCountOnce, the last funded child may
// finish, including any re-search of its position, before another is admitted.
func (info *SearchInfo) countNode() bool {
	if info.nodeCapReached() {
		info.requestNodeCapStop()
		info.Stopped = true
		return false
	}
	info.Nodes++
	if info.evaluator != nil && info.evaluator.nodeObserver != nil {
		info.evaluator.nodeObserver()
	}
	info.publishNodesIfDue(false)
	if NodeCountOnce == 0 && info.nodeCapReached() {
		info.requestNodeCapStop()
		info.Stopped = true
		return false
	}
	return true
}

func (info *SearchInfo) countLegacyNode() bool {
	info.LegacyNodes++
	return NodeCountOnce != 0 || info.countNode()
}

// Admit a legal move before its first search. The recursive entry consumes the
// marker independently, so a re-search of the same child is not counted again.
func (info *SearchInfo) startChild() bool {
	if NodeCountOnce != 0 && !info.countNode() {
		return false
	}
	info.LegalChildren++
	info.pendingChild = true
	return true
}

func (info *SearchInfo) recordChildEntry() {
	if info.pendingChild {
		info.ChildPositionsEntered++
		info.pendingChild = false
	}
}

func (info *SearchInfo) checkSearchTime(depth int, site timeCheckSite) bool {
	if info.TimeManager == nil {
		return false
	}
	if NodeCountOnce == 0 {
		return info.TimeManager.shouldStopSearchAt(depth, site)
	}
	// Until there is a completed result, let the clock enforce the hard
	// deadline and reserve without aborting on the tournament soft target.
	if info.BestMove == EmptyMove {
		depth = 0
	}
	const nodeInterval = 1024
	due := site == timeCheckIterationAdmission || info.Nodes-info.lastTimedNodes >= nodeInterval
	if due {
		info.lastTimedNodes = info.Nodes
	}
	return info.TimeManager.checkSearchTime(depth, site, due)
}

// DepthCallback is called after each depth completes during iterative deepening
type DepthCallback func(info *SearchInfo)

type iterativeSearchOptions struct {
	advanceTTAge     bool
	effectiveThreads int
	nodePublisher    *searchNodePublisher
}

func searchIterativeDeepeningUnsafe(pos *Position, maxDepth int, timeManager *TimeManager, callback DepthCallback, control *SearchControl, history *workerHistory, evaluator *workerEvaluator, tt *Cache) *SearchInfo {
	return searchIterativeDeepeningWorkerUnsafe(pos, maxDepth, timeManager, callback, control, history, evaluator, tt, iterativeSearchOptions{advanceTTAge: true, effectiveThreads: 1})
}

func searchIterativeDeepeningWorkerUnsafe(pos *Position, maxDepth int, timeManager *TimeManager, callback DepthCallback, control *SearchControl, history *workerHistory, evaluator *workerEvaluator, tt *Cache, options iterativeSearchOptions) *SearchInfo {
	if timeManager != nil {
		// Also reset for API searches reusing a manager without reconfiguring clocks.
		timeManager.scoreTime.reset()
	}
	if options.advanceTTAge {
		tt.AdvanceAge()
	}

	// Allocate buffers once for the entire search tree
	var moveBuffer [256]Move
	var captureBuffer [64]Move
	var orderedBuffer [256]Move
	var seeGains [32]int

	info := &SearchInfo{
		Nodes:            0,
		EffectiveThreads: options.effectiveThreads,
		Depth:            maxDepth,
		BestMove:         EmptyMove,
		BestScore:        -INFINITY,
		Stopped:          false,
		TimeManager:      timeManager,
		MoveBuffer:       &moveBuffer,
		CaptureBuffer:    &captureBuffer,
		OrderedBuffer:    &orderedBuffer,
		SEEGains:         &seeGains,
		Frames:           make([]searchFrame, searchFramePoolSize),
		control:          control,
		maxNodes:         control.MaxNodes(),
		history:          history,
		evaluator:        evaluator,
		tt:               tt,
		nodePublisher:    options.nodePublisher,
	}
	defer info.publishNodesIfDue(true)
	if callback != nil {
		defer refreshSearchReport(pos, info)
	}

	info.snapshotGameRepetitions(pos)
	seedRootStaticEval(pos, info)
	if T1104Cuckoo != 0 {
		info.RepStack[0], info.RepStackLen = pos.Hash(), 1
	}

	// Generate root moves without heap allocations (pseudo-legal; legality handled in search loop)
	var rootGen [256]Move
	numGen := GenerateMovesIntoBuffer(pos, rootGen[:])
	moves := rootGen[:numGen]
	if len(moves) == 0 {
		if isInCheck(pos, pos.Turn()) {
			info.BestScore = -MATE_VALUE
		} else {
			info.BestScore = 0
		}
		info.observeTermination(searchTerminationTerminal)
		return info
	}

	if SearchV2 != 0 {
		v2IterativeDeepening(pos, maxDepth, callback, info)
		return info
	}

	// Iterative deepening - start from depth 1 and go up to maxDepth
	previousScore := 0 // Track previous iteration score for aspiration windows

	terminalCompletion := false
	for currentDepth := 1; currentDepth <= maxDepth && !info.Stopped; currentDepth++ {
		// Honor an external stop even without a clock. If the last iteration
		// used its full budget, preserve it and stop before starting a new one.
		if info.shouldStopForControl(NodeCountOnce != 0) {
			info.Stopped = true
			break
		}

		// Mark the start of this iteration so the soft-stop heuristic in
		// ShouldStopSearch can measure iteration time.
		if info.TimeManager != nil {
			info.TimeManager.NewIteration()
		}

		// Reset seldepth at the top of each iteration so UCI info reports the
		// deepest reach for THIS iteration, not the max across all prior ones.
		info.SelDepth = currentDepth

		// Record this iteration's root depth as the reference for the per-path
		// extension budget (search.go ~1470): a node's net extensions along the
		// current path == depth + ply - RootDepth, which we cap to keep a
		// non-decaying checking line from recursing toward MaximumDepth.
		info.RootDepth = currentDepth

		// Check time before starting each new depth iteration
		if info.checkSearchTime(currentDepth, timeCheckIterationAdmission) {
			info.Stopped = true
			break
		}

		// T5: Modern aspiration windows. Shallow depths (<=3) search full width — a
		// stable previousScore isn't established yet and re-searches there are pure
		// waste. From depth 4 up, open a small window scaled by the previous score's
		// magnitude (delta = ASP_INIT + |prevScore|/ASP_SCORE_DIV) and
		// widen it PROGRESSIVELY on each fail below (delta grows by ASP_MULT), never
		// jumping straight to an infinite bound and never abandoning the iteration.
		// Widening caps naturally at +/-INFINITY (a full-width search always lands
		// in-window), so the iteration always completes.
		var alpha, beta, delta int
		if currentDepth <= 3 {
			alpha = -INFINITY
			beta = INFINITY
		} else {
			scoreAbs := previousScore
			if scoreAbs < 0 {
				scoreAbs = -scoreAbs
			}
			delta = ASP_INIT + scoreAbs/ASP_SCORE_DIV
			alpha = previousScore - delta
			beta = previousScore + delta
		}

		// Aspiration re-search loop. T5: runs until the score lands inside the
		// window or the clock stops — the window widens progressively on each fail
		// (below), so there is no attempt cap and no discarded iteration. attempts
		// still drives the window-held-on-first-attempt time-management signal.
		iterationComplete := false
		attempts := 0

		for !iterationComplete {
			attempts++

			// Check time before attempting search
			if info.checkSearchTime(currentDepth, timeCheckActiveSearch) {
				info.Stopped = true
				break
			}

			// Snapshot the window for this attempt before the move loop mutates alpha.
			// Classification at the end must compare against the original window, not
			// the alpha that was raised by successful moves during the loop.
			windowAlpha := alpha
			windowBeta := beta

			// Root search with aspiration window
			var orderedRoot [256]Move
			orderedCount := info.history.orderMovesIntoBufferWithDepth(moves, 0, orderedRoot[:], pos) // killers are ply-keyed; root is ply 0
			// S6: search the previous iteration's best move first — a good alpha early
			// tightens pruning and gives time management a best-move stability signal.
			// info.BestMove holds the last COMPLETED depth's best move.
			if info.BestMove != EmptyMove {
				for i := 1; i < orderedCount; i++ {
					if orderedRoot[i] == info.BestMove {
						orderedRoot[0], orderedRoot[i] = orderedRoot[i], orderedRoot[0]
						break
					}
				}
			}
			var completedRootQuiets h1CompletedQuietBuffer
			completedRootQuietCount := 0
			iterationBestScore := -INFINITY
			iterationBestMove := EmptyMove
			bestMoveNodes := uint64(0)      // T1e: nodes spent inside the current best move's subtree
			attemptStartNodes := info.Nodes // T1e: node baseline for this attempt's per-move attribution
			rootInCheck := pos.IsInCheck()  // root position: don't root-LMR while in check
			legalRoot := 0                  // count of LEGAL root moves (PVS first-move + LMR index)

			for oi := 0; oi < orderedCount; oi++ {
				move := orderedRoot[oi]
				// Check time before each move
				if info.checkSearchTime(currentDepth, timeCheckActiveSearch) {
					info.Stopped = true
					break
				}
				if move.IsCastle() && !isLegalCastle(pos, move) {
					continue
				}

				// Explore root moves with MakeMove (the search make), NOT GameMakeMove:
				// the game-history map (pos.Positions) must count only positions actually
				// PLAYED, so root exploration must not increment it. GameMakeMove here
				// inflated Positions[child] for the very position the ply-1 child then
				// reads, so a 2nd occurrence (true count 1) looked like count 2 and the
				// child's "count >= 2 == threefold" check declared a bogus draw.
				// Thread lastMovePlayed so the counter-move heuristic sees the
				// actual predecessor inside search, not a stale global.
				savedLast := info.history.GetLastMovePlayed()
				evalMove := info.evaluator.mustPrepareMove(pos, move)
				ep, tag, hc, _ := pos.MakeMove(move)
				info.prefetchTT(pos)
				if isInCheck(pos, move.MovingPiece().Color()) {
					pos.UnMakeMove(move, tag, ep, hc)
					continue
				}
				nodesBefore := info.Nodes // T1e: node count before searching this root move's subtree
				if !info.startChild() {
					pos.UnMakeMove(move, tag, ep, hc)
					break
				}
				info.evaluator.mustPushMadeMove(pos, evalMove, move, tag, ep, hc)
				info.history.SetLastMovePlayed(move)
				info.MoveStack[0] = move
				legalRoot++
				if h1NewHistoryProducer && h1QuietMove(move) {
					h1AppendCompletedQuiet(&completedRootQuiets, &completedRootQuietCount, move)
				}
				var score int
				if legalRoot == 1 {
					// First legal root move: full window + PV (establishes alpha / the PV line).
					score = -alphaBetaPV(pos, currentDepth-1, 1, -beta, -alpha, true, true, false, info)
				} else {
					// Root PVS + root LMR. NGN previously full-windowed EVERY root move at full
					// depth (waste on moves 2..N); CounterGo scouts later root moves with a null
					// window and reduces late quiet ones. The root is always PV and uses
					// history only with fractional LMR enabled.
					reduction := 0
					givesCheck := pos.IsInCheck()                                              // we made `move`; side-now-to-move in check == move gave check
					if SearchToggles.LMR && currentDepth >= LMR_FULL_DEPTH && legalRoot > 4 && // root: only reduce move 5+ (keep best+captures+killers+top-history full-depth)
						!move.IsCapture() && move.PromoType() == NoType && !rootInCheck && !givesCheck {
						d := currentDepth
						if d > 63 {
							d = 63
						}
						m := legalRoot
						if m > 63 {
							m = 63
						}
						reduction = lmrTable[d][m]
						if T1104_LMR_FRACTIONAL != 0 || lmrHistFrac != 0 {
							statScore := info.history.GetHistoryScore(move, savedLast, EmptyMove)
							reduction = quietLMRFractionalReduction(currentDepth, legalRoot, true, true, statScore, false, info.history.IsKillerMove(move, 0), 0)
						}
						if reduction >= currentDepth-1 {
							reduction = currentDepth - 2
						}
						if reduction < 0 {
							reduction = 0
						}
					}
					// Null-window scout at (possibly) reduced depth.
					score = -alphaBetaPV(pos, currentDepth-1-reduction, 1, -alpha-1, -alpha, false, true, true, info)
					if info.Stopped {
						info.evaluator.mustPop()
						pos.UnMakeMove(move, tag, ep, hc)
						info.history.SetLastMovePlayed(savedLast)
						break
					}
					// A reduced scout that beat alpha may have under-counted it: re-verify at
					// full depth (null window) before trusting it.
					if reduction > 0 && score > alpha {
						score = -alphaBetaPV(pos, currentDepth-1, 1, -alpha-1, -alpha, false, true, true, info)
						if info.Stopped {
							info.evaluator.mustPop()
							pos.UnMakeMove(move, tag, ep, hc)
							info.history.SetLastMovePlayed(savedLast)
							break
						}
					}
					// Scout failed high inside the window: full-window re-search (root is PV).
					if score > alpha && score < beta {
						score = -alphaBetaPV(pos, currentDepth-1, 1, -beta, -alpha, true, true, false, info)
					}
				}
				info.evaluator.mustPop()
				pos.UnMakeMove(move, tag, ep, hc)
				info.history.SetLastMovePlayed(savedLast)
				if info.Stopped {
					break
				}

				if !info.countLegacyNode() {
					break
				}
				moveNodes := info.Nodes - nodesBefore // T1e: this root move's subtree node cost

				if score > iterationBestScore {
					iterationBestScore = score
					iterationBestMove = move
					bestMoveNodes = moveNodes // the new best move so far owns this many nodes
				}

				if score > alpha {
					alpha = score
				}

				// Beta cutoff
				if alpha >= beta {
					break
				}
			}

			// If the clock interrupted this iteration mid-flight, its results are
			// partial: child searches were cut off and returned unreliable scores, so
			// iterationBestMove may be a half-searched (often blundering) move. Discard
			// the interrupted iteration entirely and keep the last fully-completed
			// iteration's best move. Without this guard a partial iteration can still
			// land in the in-window branch below and overwrite the good move — the root
			// cause of catastrophic time-pressure blunders.
			if info.Stopped {
				break
			}
			// Pseudo-legal generation can be non-empty even when every move is
			// illegal (for example a castle while in double check). Do not leave
			// the root at -INFINITY after filtering those moves.
			if legalRoot == 0 {
				if isInCheck(pos, pos.Turn()) {
					info.BestScore = -MATE_VALUE
				} else {
					info.BestScore = 0
				}
				info.BestMove = EmptyMove
				info.observeTermination(searchTerminationTerminal)
				return info
			}
			if h1NewHistoryProducer {
				info.history.updatePawnQuiets(pos,
					h1CompletedQuiets(&completedRootQuiets, completedRootQuietCount),
					iterationBestMove, currentDepth, windowAlpha, iterationBestScore)
				info.history.h1UpdateCompletedNode(
					h1CompletedQuiets(&completedRootQuiets, completedRootQuietCount),
					iterationBestMove,
					info.history.GetLastMovePlayed(),
					EmptyMove,
					currentDepth,
					windowAlpha,
					iterationBestScore,
				)
			}

			// Classify against the original window (windowAlpha/windowBeta), not the
			// alpha that was mutated during the move loop. Otherwise every successful
			// iteration looks like a fail-low because alpha was just raised to
			// iterationBestScore.
			if iterationBestScore <= windowAlpha && currentDepth > 3 {
				// Fail low: grow delta and widen alpha downward (anchored on the
				// score center), keeping the upper bound tight. The +1 floor on the
				// growth guarantees delta strictly increases even when the
				// percentage term truncates to zero, so alpha reaches -INFINITY in
				// a bounded number of re-searches.
				info.AspFailLows++
				grow := delta * (ASP_MULT - 100) / 100
				if grow < 1 {
					grow = 1
				}
				delta += grow
				alpha = previousScore - delta
				if alpha < -INFINITY {
					alpha = -INFINITY
				}
				beta = windowBeta
			} else if iterationBestScore >= windowBeta && currentDepth > 3 {
				// Fail high: grow delta and widen beta upward, keeping the lower
				// bound tight. Symmetric to the fail-low branch.
				info.AspFailHighs++
				grow := delta * (ASP_MULT - 100) / 100
				if grow < 1 {
					grow = 1
				}
				delta += grow
				beta = previousScore + delta
				if beta > INFINITY {
					beta = INFINITY
				}
				alpha = windowAlpha
			} else {
				// Search completed successfully within the window. Feed the time
				// manager the decision-stability signal: did the best move change vs
				// the last completed iteration, and did the window hold on the first
				// attempt (attempts==1 ⇒ no fail-high/fail-low re-search). info.BestMove
				// still holds the PREVIOUS completed iteration's move at this point.
				bestMoveChanged := iterationBestMove != info.BestMove
				if bestMoveChanged && currentDepth > 1 {
					info.RootBestMoveChanges++
				}
				info.BestScore = iterationBestScore
				info.BestMove = iterationBestMove
				previousScore = iterationBestScore
				iterationComplete = true
				if info.TimeManager != nil {
					// T1e: fraction of this attempt's nodes spent inside the best move's
					// subtree. totalAttemptNodes is the exact sum of the per-move deltas
					// (info.Nodes only advances inside the move loop), so the fraction is
					// bestMoveNodes/totalAttemptNodes in (0,1]. Feeds nodeEffortFactor.
					totalAttemptNodes := info.Nodes - attemptStartNodes
					bestMoveNodeFraction := 0.0
					if totalAttemptNodes > 0 {
						bestMoveNodeFraction = float64(bestMoveNodes) / float64(totalAttemptNodes)
					}
					info.TimeManager.ReportCompletedIteration(bestMoveChanged, attempts == 1, bestMoveNodeFraction, iterationBestScore)
					info.TimeManager.observeCompletedIteration(currentDepth, attempts)
				}
			}
		}

		// Only commit the new depth and emit UCI info when the iteration actually
		// completed. T5 never abandons an iteration to widening exhaustion, so the
		// only way to reach here incomplete is a search stop, in which case we keep
		// the previous completed depth/best move (info.AspAbandoned stays 0).
		if iterationComplete {
			info.Depth = currentDepth
			info.publishNodesIfDue(true)
			if callback != nil && info.BestMove != EmptyMove {
				refreshSearchReport(pos, info)
				callback(info)
			}

			// A cached mate must survive enough completed root depth to cover its
			// distance plus a small verification margin. Stopping at depth one can
			// preserve a qsearch/TT mate that ignores an available repetition.
			const mateStopMargin = 5
			if currentDepth > mateStopMargin && !(sf17FullNodeBudget && info.maxNodes > 0) &&
				(info.BestScore >= MATE_VALUE-(currentDepth-mateStopMargin) ||
					info.BestScore <= -MATE_VALUE+(currentDepth-mateStopMargin)) {
				terminalCompletion = true
				break
			}
		}
	}
	if !info.Stopped {
		reason := searchTerminationDepthComplete
		if terminalCompletion {
			reason = searchTerminationTerminal
		}
		info.observeTermination(reason)
	}

	return info
}

// refreshSearchReport copies reporting-only TT state while the receiver session
// and model lease are already held. Search decisions never read these fields.
func refreshSearchReport(pos *Position, info *SearchInfo) {
	info.PVLength = 0
	clear(info.PV[:])
	if info.BestMove != EmptyMove && info.Depth > 0 {
		maxLength := info.Depth
		if maxLength < 32 {
			maxLength = 32
		}
		if maxLength > len(info.PV) {
			maxLength = len(info.PV)
		}
		pv := extractPVFromTT(info.tt, pos, info.BestMove, maxLength, info.evaluator.Identity().backend)
		info.PVLength = copy(info.PV[:], pv)
	}
	info.Hashfull = info.tt.Consumed()
}

// ExtractPVFromTT reconstructs the principal variation by walking the
// transposition table from the current position. firstMove is applied at the
// root (since the iterative-deepening root loop doesn't write a TT entry there);
// subsequent moves are read from Exact (PV) TT entries until a miss, a
// non-Exact bound, an illegal move, a terminal position, or maxLength is reached.
// A move that creates the terminal position remains in the returned PV.
//
// The position is mutated during the walk and restored before return. Caller
// must run this only after a search iteration has completed (no concurrent
// search writes).
func extractPVFromTT(tt *Cache, pos *Position, firstMove Move, maxLength int, backend evaluatorBackend) []Move {
	if maxLength <= 0 || firstMove == EmptyMove {
		return nil
	}
	type undoEntry struct {
		move Move
		ep   Square
		tag  PositionState
		hc   uint8
	}
	pv := make([]Move, 0, maxLength)
	undoStack := make([]undoEntry, 0, maxLength)
	defer func() {
		for i := len(undoStack) - 1; i >= 0; i-- {
			e := undoStack[i]
			pos.UnMakeMove(e.move, e.tag, e.ep, e.hc)
		}
	}()

	// Search MakeMove deliberately does not touch the game-history map. Take a
	// private count snapshot instead: the PV walk must account for occurrences
	// before the root without mutating Positions or copying its live mutex.
	pos.positionsMutex.RLock()
	repetitions := make(map[uint64]int, len(pos.Positions)+maxLength)
	for hash, count := range pos.Positions {
		repetitions[hash] = count
	}
	pos.positionsMutex.RUnlock()
	rootHash := pos.Hash()
	if repetitions[rootHash] == 0 {
		repetitions[rootHash] = 1
	}
	// A supplied best move cannot cross a game boundary that already exists at
	// the root. Check only draw predicates here: successful first-move
	// validation below already proves that the root is not mate or stalemate.
	if pvDrawTerminal(pos, repetitions[rootHash]) {
		return nil
	}

	apply := func(m Move) bool {
		legal := false
		for _, lm := range GenerateLegalMoves(pos) {
			if lm == m {
				legal = true
				break
			}
		}
		if !legal {
			return false
		}
		ep, tag, hc, ok := pos.MakeMove(m)
		if !ok {
			return false
		}
		undoStack = append(undoStack, undoEntry{m, ep, tag, hc})
		pv = append(pv, m)
		return true
	}

	if !apply(firstMove) {
		return nil
	}

	hash := pos.Hash()
	repetitions[hash]++
	for !pvPositionTerminal(pos, repetitions[hash]) && len(pv) < maxLength {
		ttMove, _, _, ttNodeType, ttHit, _ := tt.Get(searchTTKey(hash, pos.HalfMoveClock, backend))
		if !ttHit || ttMove == EmptyMove || ttNodeType != Exact {
			break
		}
		if !apply(ttMove) {
			break
		}
		hash = pos.Hash()
		repetitions[hash]++
	}

	return pv
}

// pvPositionTerminal applies game boundaries while reconstructing reported PVs.
// Repetition uses the walker's private history snapshot; IsDraw supplies the
// engine's existing insufficient-material rule, while the explicit >= 100 check
// matches the FIDE fifty-move boundary (IsDraw historically uses > 100).
func pvPositionTerminal(pos *Position, repetitionCount int) bool {
	if !pos.HasLegalMove() {
		return true
	}
	return pvDrawTerminal(pos, repetitionCount)
}

func pvDrawTerminal(pos *Position, repetitionCount int) bool {
	return repetitionCount >= 3 || pos.HalfMoveClock >= 100 || pos.IsDraw()
}

// SearchFixed runs a single fixed-depth search and is a DIAGNOSTIC instrument
// only (profiling, fixed-depth node counts, cmd/trace_move). Production play uses
// SearchIterativeDeepening via the UCI loop. It shares alphaBetaPV with the
// production search, so repetition detection, the per-path extension budget, and
// stop handling are IDENTICAL to production. It diverges only in the root move
// loop: it full-windows every root move with no root PVS and no root LMR, so its
// node counts are LARGER than production's and are NOT comparable as a strength or
// EBF measure. SearchFixed returns the exact FULL-WIDTH minimax value at the given
// depth; production's PVS/LMR/aspiration only approximate it (typically within a
// few cp), so the two agree on the best move and track within search noise but are
// NOT centipawn-identical (guarded by TestSearchFixedMatchesProductionScore). Do
// not draw strength conclusions from it.
func searchFixedUnsafe(pos *Position, depth int, timeManager *TimeManager, control *SearchControl, history *workerHistory, evaluator *workerEvaluator, tt *Cache) *SearchInfo {
	if timeManager != nil {
		timeManager.scoreTime.reset()
	}
	// Allocate buffers once for the entire search tree
	var moveBuffer [256]Move
	var captureBuffer [64]Move
	var orderedBuffer [256]Move
	var seeGains [32]int

	info := &SearchInfo{
		Nodes:            0, // Fresh node count for each depth
		EffectiveThreads: 1,
		Depth:            depth,
		RootDepth:        depth,
		BestMove:         EmptyMove,
		BestScore:        -INFINITY,
		Stopped:          false,
		TimeManager:      timeManager,
		MoveBuffer:       &moveBuffer,
		CaptureBuffer:    &captureBuffer,
		OrderedBuffer:    &orderedBuffer,
		SEEGains:         &seeGains,
		Frames:           make([]searchFrame, searchFramePoolSize),
		control:          control,
		maxNodes:         control.MaxNodes(),
		history:          history,
		evaluator:        evaluator,
		tt:               tt,
	}

	alpha := -INFINITY
	beta := INFINITY

	var rootGen [256]Move
	numGen := GenerateMovesIntoBuffer(pos, rootGen[:])
	moves := rootGen[:numGen]
	if len(moves) == 0 {
		if isInCheck(pos, pos.Turn()) {
			info.BestScore = -MATE_VALUE
		} else {
			info.BestScore = 0
		}
		return info
	}

	info.snapshotGameRepetitions(pos)
	seedRootStaticEval(pos, info)
	if T1104Cuckoo != 0 {
		info.RepStack[0], info.RepStackLen = pos.Hash(), 1
	}

	var orderedRoot [256]Move
	orderedCount := info.history.orderMovesIntoBufferWithDepth(moves, 0, orderedRoot[:], pos) // killers are ply-keyed; root is ply 0
	legalRoot := 0

	for oi := 0; oi < orderedCount; oi++ {
		move := orderedRoot[oi]
		// Check if search was stopped
		if info.Stopped {
			break
		}

		// Check time before each move in fixed depth search
		if info.checkSearchTime(depth, timeCheckActiveSearch) {
			info.Stopped = true
			break
		}
		if move.IsCastle() && !isLegalCastle(pos, move) {
			continue
		}

		savedLast := info.history.GetLastMovePlayed()
		evalMove := info.evaluator.mustPrepareMove(pos, move)
		ep, tag, hc, _ := pos.MakeMove(move)
		info.prefetchTT(pos)
		movingColor := move.MovingPiece().Color()
		if isInCheck(pos, movingColor) {
			pos.UnMakeMove(move, tag, ep, hc)
			continue
		}
		if !info.startChild() {
			pos.UnMakeMove(move, tag, ep, hc)
			break
		}
		info.evaluator.mustPushMadeMove(pos, evalMove, move, tag, ep, hc)
		info.history.SetLastMovePlayed(move)
		info.MoveStack[0] = move
		legalRoot++
		score := -alphaBetaPV(pos, depth-1, 1, -beta, -alpha, true, true, false, info)
		if info.Stopped {
			info.evaluator.mustPop()
			pos.UnMakeMove(move, tag, ep, hc)
			info.history.SetLastMovePlayed(savedLast)
			break
		}

		// Mate threat extension: if we found a very high score, search deeper to find mate
		if score >= MATE_IN_MAX && depth <= 2 {
			score = -alphaBetaPV(pos, depth+2, 1, -beta, -alpha, true, true, false, info)
			if info.Stopped {
				info.evaluator.mustPop()
				pos.UnMakeMove(move, tag, ep, hc)
				info.history.SetLastMovePlayed(savedLast)
				break
			}
			if !info.countLegacyNode() {
				info.evaluator.mustPop()
				pos.UnMakeMove(move, tag, ep, hc)
				info.history.SetLastMovePlayed(savedLast)
				break
			}
		}

		info.evaluator.mustPop()

		pos.UnMakeMove(move, tag, ep, hc)
		info.history.SetLastMovePlayed(savedLast)
		if !info.countLegacyNode() {
			break
		}

		if score > info.BestScore {
			info.BestScore = score
			info.BestMove = move
		}

		if score > alpha {
			alpha = score
		}

		if alpha >= beta {
			break
		}
	}
	if !info.Stopped && legalRoot == 0 {
		if isInCheck(pos, pos.Turn()) {
			info.BestScore = -MATE_VALUE
		} else {
			info.BestScore = 0
		}
		info.BestMove = EmptyMove
	}

	return info
}

func alphaBeta(pos *Position, depth int, alpha int, beta int, info *SearchInfo) int {
	return alphaBetaPV(pos, depth, 0, alpha, beta, true, true, false, info) // Root is always PV
}

// unknownStaticEval marks a StaticEvalStack slot that holds no usable eval: an
// in-check node has no static eval, so it stores this instead of a number.
const unknownStaticEval = -INFINITY

// improvingVsPrevTurn reports whether the side to move is trending up — its
// static eval beats the one from its previous turn, two plies back.
//
// T17: the reference slot can be unknown (an in-check ancestor stores
// unknownStaticEval), so an unknown reference falls back four plies, and
// improving stays false when nothing usable is on the stack. Comparing against
// the sentinel as if it were a value made every such node unconditionally
// "improving", which mis-set four pruning knobs at once (RFP margin, futility
// margin, LMP threshold, LMR reduction).
func improvingVsPrevTurn(stack *[MaximumDepth]int, ply int, staticEval int) bool {
	for back := 2; back <= 4; back += 2 {
		if ply < back {
			return false
		}
		if prev := stack[ply-back]; prev != unknownStaticEval {
			return staticEval > prev
		}
	}
	return false
}

// seedRootStaticEval writes the root's corrected static eval into slot 0.
//
// T17: nothing else ever writes slot 0 — alphaBetaPV is only entered at ply >= 1
// — so without this a node at ply 2 compared its eval against a zeroed slot and
// computed "is my eval positive" rather than "is my eval trending up". The value
// mirrors the non-check branch of alphaBetaPV (raw eval plus all three
// correction tables); a root in check has no static eval and seeds the sentinel.
func seedRootStaticEval(pos *Position, info *SearchInfo) {
	if isInCheck(pos, pos.Turn()) {
		info.StaticEvalStack[0] = unknownStaticEval
		info.alternateEvalStack[0] = unknownStaticEval
		return
	}
	stm := pos.Turn()
	corrIdx := pawnCorrectionIndex(pos.Board.pieces[WhitePawn], pos.Board.pieces[BlackPawn])
	nonPawnCorrIdx := nonPawnCorrectionIndex(pos.Board.WhiteOccupancy()&^pos.Board.pieces[WhitePawn], pos.Board.BlackOccupancy()&^pos.Board.pieces[BlackPawn])
	minorCorrIdx := minorCorrectionIndex(pos.Board.pieces[WhiteKnight]|pos.Board.pieces[WhiteBishop], pos.Board.pieces[BlackKnight]|pos.Board.pieces[BlackBishop])
	info.StaticEvalStack[0] = info.history.moreCorrection(pos, EmptyMove) + info.evaluator.searchStaticEval(pos) + info.history.correctionValue(stm, corrIdx) + info.history.nonPawnCorrectionValue(stm, nonPawnCorrIdx) + info.history.minorCorrectionValue(stm, minorCorrIdx)
	info.alternateEvalStack[0] = info.StaticEvalStack[0]
}

// Snapshot only the hashes that can trigger the pre-root repetition rule.
func (info *SearchInfo) snapshotGameRepetitions(pos *Position) {
	if RepSnapshot == 0 {
		return
	}
	info.gameRepetitions = make(map[uint64]struct{})
	pos.positionsMutex.RLock()
	for hash, count := range pos.Positions {
		if count >= 2 {
			info.gameRepetitions[hash] = struct{}{}
		}
	}
	pos.positionsMutex.RUnlock()
}

// TT bounds back up clock-dependent evaluations when NNUE damping is enabled.
// Scope them by clock and keep the usual board hash for repetition detection.
func searchTTKey(hash uint64, halfMoveClock uint8, backend evaluatorBackend) uint64 {
	if NNUERule50 != 0 && backend != evaluatorBackendHCE {
		hash ^= (uint64(halfMoveClock) + 1) * 0x9e3779b97f4a7c15
	}
	return hash
}

func (info *SearchInfo) ttKey(hash uint64, halfMoveClock uint8) uint64 {
	return searchTTKey(hash, halfMoveClock, info.evaluator.Identity().backend)
}

func (info *SearchInfo) prefetchTT(pos *Position) {
	info.tt.prefetch(info.ttKey(pos.Hash(), pos.HalfMoveClock))
}

// searchDrawScore applies the same terminal rules in the main and quiescence
// searches. Game history contains played positions only; RepStack contains
// ancestors of this invocation, with same-position verification entries hidden.
func searchDrawScore(pos *Position, ply int, hash uint64, info *SearchInfo) (int, bool) {
	// Checkmate ends the game before a fifty-move draw can be claimed. Check
	// this before IsDraw too, since that helper includes the halfmove clock.
	if pos.HalfMoveClock >= 100 {
		if pos.IsInCheck() && !pos.HasLegalMove() {
			return -MATE_VALUE + ply, true
		}
		return 0, true
	}
	if pos.IsDraw() {
		return 0, true
	}
	// An irreversible move makes all pre-root positions unreachable.
	if int(pos.HalfMoveClock) >= ply {
		if info.gameRepetitions != nil {
			if _, repeated := info.gameRepetitions[hash]; repeated {
				return 0, true
			}
		} else if pos.Positions != nil {
			pos.positionsMutex.RLock()
			count := pos.Positions[hash]
			pos.positionsMutex.RUnlock()
			if count >= 2 {
				return 0, true
			}
		}
	}
	lo := info.RepStackLen - int(pos.HalfMoveClock)
	if lo < 0 {
		lo = 0
	}
	for i := info.RepStackLen - 1; i >= lo; i-- {
		if info.RepStack[i] == hash {
			return 0, true
		}
	}
	return 0, false
}

func alphaBetaPV(pos *Position, depth int, ply int, alpha int, beta int, isPV bool, canNull bool, cutNode bool, info *SearchInfo) int {
	info.recordChildEntry()
	if ply > info.SelDepth {
		info.SelDepth = ply
	}
	// NodeCountOnce checks the budget at admission so this child can finish.
	if info.shouldStopForControl(NodeCountOnce == 0) {
		info.Stopped = true
		return stoppedSearchScore
	}

	// Check time limit if we have a time manager (now cheap to call frequently)
	if info.checkSearchTime(depth, timeCheckActiveSearch) {
		info.Stopped = true
		return stoppedSearchScore
	}

	// Safety check for excessive depth (use MaximumDepth constant)
	if depth > MaximumDepth {
		return info.evaluator.LegacyUndampedSTM(pos)
	}

	// Safety check for negative depth (bug prevention)
	if depth < 0 {
		return info.evaluator.LegacyUndampedSTM(pos)
	}

	// Safety check for excessive ply: no legal search should recurse past
	// MaximumDepth plies. A check extension restores depth (nextDepth == depth
	// when givesCheck), so a non-decaying checking line — perpetual check or a
	// king hunt — never bottoms out and recurses until a ply-indexed array
	// (e.g. PV[MaximumDepth]) overflows. The clock unwinds it in real games;
	// fixed-depth analysis has no clock, so it crashes outright.
	if ply >= MaximumDepth {
		return info.evaluator.LegacyUndampedSTM(pos)
	}

	// Quiescence owns the horizon frame and checks terminal positions itself.
	if depth == 0 {
		return quiescence(pos, alpha, beta, ply, info)
	}

	// Compute hash once and reuse for repetition detection and TT probe.
	hash := pos.Hash()

	if score, drawn := searchDrawScore(pos, ply, hash, info); drawn {
		return score
	}
	incomingAlpha := alpha
	cycleMove := cuckooRepetitionMove(pos, ply, alpha, hash, info)
	if cycleMove != EmptyMove {
		alpha = 0
		if alpha >= beta {
			return alpha
		}
	}

	// Probe transposition table
	origAlpha := alpha
	ttHash := info.ttKey(hash, pos.HalfMoveClock)

	ttMove, ttEvalRaw, ttDepth, ttNodeType, ttHit, ttPvEntry := info.tt.Get(ttHash)

	// T19: ttPv marks a node that has ever been searched as PV — either it is PV
	// now, or a previous search stored it as such. It is STICKY (once true it is
	// re-stored true) so the mark survives the node dropping out of the PV, which
	// is the whole point: those nodes still deserve less reduction later.
	nodeTTPv := isPV || (ttHit && ttPvEntry)
	info.TTProbes++
	ttEval := scoreFromTT(ttEvalRaw, ply)

	// Singular verification root: this node is being re-searched with one move
	// excluded, so the cached entry (which reflects the full search INCLUDING the
	// excluded move) must not short-circuit it — otherwise the verification just
	// returns the original score and never proves singularity. Probe still runs
	// for move ordering; only the cutoff and the (corrupting) store are skipped.
	inSingular := info.ExcludedMove != EmptyMove && ply == info.ExcludedPly
	// A multi-cut must be supported by a searched alternative at this root.
	multiCutVerification := multiCut != 0 && inSingular

	allowTTCutoff := TTRule50Guard == 0 || int(pos.HalfMoveClock) < TTRule50Guard
	if allowTTCutoff && ttHit && !isPV && ttDepth >= int8(depth) && !inSingular && (cycleMove == EmptyMove || ttEval >= 0) {
		info.TTHits++
		switch ttNodeType {
		case Exact:
			return ttEval
		case LowerBound:
			if ttEval >= beta {
				info.TTCutoffs++
				return ttEval
			}
		case UpperBound:
			if ttEval <= alpha {
				return ttEval
			}
		}
	}

	// Only searches that get past the TT cutoff need to extend the path.
	// Reserve buffers later, when this invocation first needs to generate moves.
	savedRepLen, frameIdx := info.RepStackLen, info.FrameDepth
	if savedRepLen < len(info.RepStack) {
		info.RepStack[savedRepLen] = hash
		info.RepStackLen = savedRepLen + 1
	}
	repLen := info.RepStackLen
	defer func() { info.RepStackLen, info.FrameDepth = savedRepLen, frameIdx }()

	// Internal Iterative Deepening (IID)
	// When we have no TT move at high depth, do a reduced search to find one
	if iirV2 == 0 && SearchToggles.IID && ttMove == EmptyMove && depth >= tuneIIDDepth && isPV {
		// Search at reduced depth to get a good move for ordering
		iidDepth := depth - tuneIIDReduction
		if iidDepth < 1 {
			iidDepth = 1
		}
		// This re-enters alphaBetaPV on the SAME position (no move made). The
		// current node already pushed its hash onto info.RepStack above, so the
		// re-entry would otherwise hit its own hash in the search-path repetition
		// scan and return a bogus draw (0). Hide our entry for the duration.
		info.IIDSearches++
		info.RepStackLen = savedRepLen
		alphaBetaPV(pos, iidDepth, ply, alpha, beta, true, true, cutNode, info)
		info.RepStackLen = repLen
		if info.Stopped {
			return stoppedSearchScore
		}
		// Re-probe TT to get the move we just found
		ttMove, _, _, _, _, _ = info.tt.Get(ttHash)
	}

	// Internal Iterative Reduction (IIR): a cut-node that reaches this depth with no
	// hash move is poorly explored — searching it at full depth pays for ordering we
	// don't have. Trim one ply instead (the modern, search-free complement to the IID
	// block above, which only helps PV nodes). It shrinks the EBF at the ~3/4 of
	// middlegame nodes that carry no TT move (2026-06-29 sd_order data). Gated to
	// cutNode (not all-nodes) and skipped in low-material positions (accPhase < 8):
	// endgames are low-branching and need depth, where reducing no-TT-move nodes cost
	// ~2-4 ply in the probe and turned the unguarded version net-negative.
	// RFP and NMP eligibility use the depth before this node's IIRv2 reduction.
	// Incoming depth already accounts for reductions made by the parent.
	pruningDepth := depth
	if depth >= tuneIIRDepth {
		if iirV2 != 0 {
			// A qsearch move can still order moves, but it cannot certify main-search depth.
			if (isPV || cutNode) && (ttMove == EmptyMove || ttDepth <= 0 || int(ttDepth)+iirV2TTDepthOffset < depth) {
				depth--
				info.IIRReductions++
			}
		} else if ttMove == EmptyMove && cutNode && pos.Board.accPhase >= tuneIIRPhase {
			depth--
			pruningDepth = depth
			info.IIRReductions++
		}
	}

	// Mate distance pruning - don't look for mates that are too far away.
	// Use ply (distance from root) directly. Earlier code computed
	// `info.Depth - depth`, but info.Depth is only set after iteration
	// completion (line 618), so during the tree walk it was either maxDepth
	// (first iteration) or the prior completed depth — i.e. wrong.
	mateAlpha := -MATE_VALUE + ply
	mateBeta := MATE_VALUE - ply - 1

	if alpha < mateAlpha {
		alpha = mateAlpha
	}
	if beta > mateBeta {
		beta = mateBeta
	}
	if alpha >= beta {
		return alpha
	}

	// Check if we're in check before attempting null move. The InCheck tag is
	// maintained for the side to move on every entry path (ParseFEN at the root,
	// makeMoveHelper after a move, preserved across IID/singular re-entry, and
	// clear after a null move since NMP only fires when !inCheck), so read it
	// instead of rescanning (N2, node-identical).
	inCheck := pos.IsInCheck()

	// Static eval for this node, computed once and reused by RFP/futility and the
	// improving heuristic. Undefined in check, so inherit the value from two plies
	// ago to keep the improving chain sane across checking plies.
	stm := pos.Turn()
	var staticEval int
	rawStaticEval := unknownStaticEval
	var corrIdx int        // pawn-correction slot; valid only when !inCheck
	var nonPawnCorrIdx int // non-pawn-correction slot; valid only when !inCheck
	var minorCorrIdx int   // minor-piece-correction slot; valid only when !inCheck
	// T4: corrStaticEval is the CORRECTED static (raw + correction) captured BEFORE the S7 TT-refinement
	// overwrites staticEval — the corrhist learning target. NGN's corrhist uses the gravity update
	// (updatePawnCorrection, same form as gravityUpdate), which converges to the full correction only when
	// it learns from the corrected value; learning from raw would saturate the entry to the clamp limit.
	corrStaticEval := unknownStaticEval
	alternateEval := unknownStaticEval
	previous := EmptyMove
	if T1104CorrMore != 0 && ply > 0 {
		previous = info.MoveStack[ply-1]
	}
	if inCheck {
		if ply >= 2 {
			staticEval = info.StaticEvalStack[ply-2]
			alternateEval = info.alternateEvalStack[ply-2]
		} else {
			staticEval = unknownStaticEval
		}
	} else {
		corrIdx = pawnCorrectionIndex(pos.Board.pieces[WhitePawn], pos.Board.pieces[BlackPawn])
		nonPawnCorrIdx = nonPawnCorrectionIndex(pos.Board.WhiteOccupancy()&^pos.Board.pieces[WhitePawn], pos.Board.BlackOccupancy()&^pos.Board.pieces[BlackPawn])
		minorCorrIdx = minorCorrectionIndex(pos.Board.pieces[WhiteKnight]|pos.Board.pieces[WhiteBishop], pos.Board.pieces[BlackKnight]|pos.Board.pieces[BlackBishop])
		rawStaticEval = info.evaluator.searchStaticEval(pos)
		staticEval = info.history.moreCorrection(pos, previous) + rawStaticEval + info.history.correctionValue(stm, corrIdx) + info.history.nonPawnCorrectionValue(stm, nonPawnCorrIdx) + info.history.minorCorrectionValue(stm, minorCorrIdx)
		corrStaticEval = staticEval // T4: capture the corrected static (raw + pawn + non-pawn + minor) BEFORE S7 overwrites it (all tables' learn target)
		// S7: a search-refined TT score is a sharper static estimate than a fresh
		// eval for the margin heuristics below (RFP/futility/NMP/improving). Use it
		// when the stored bound brackets it. Skip mate scores (would distort margins)
		// and the singular-verification root (keep its pruning behaviour unchanged).
		// At high halfmove clocks a cached score could otherwise cut via RFP.
		if allowTTCutoff && ttHit && !inSingular && abs(ttEval) < MATE_IN_MAX {
			if ttNodeType == Exact ||
				(ttNodeType == LowerBound && ttEval > staticEval) ||
				(ttNodeType == UpperBound && ttEval < staticEval) {
				staticEval = ttEval
			}
		}
	}

	// Compare each value against the matching eval policy on the current path.
	// The selected policy affects improving; margins still use staticEval.
	stackEval := staticEval
	if !inCheck {
		alternateEval = corrStaticEval
		if EvalStackRaw != 0 {
			stackEval, alternateEval = alternateEval, stackEval
		}
	}
	info.StaticEvalStack[ply] = stackEval
	info.alternateEvalStack[ply] = alternateEval
	improving := !inCheck && improvingVsPrevTurn(&info.StaticEvalStack, ply, stackEval)
	if !inCheck && improving != improvingVsPrevTurn(&info.alternateEvalStack, ply, alternateEval) {
		info.ImprovingDifferences++
	}

	// Extended futility pruning (depths 1-3) and reverse futility pruning
	var futilityPrune bool

	// When using reduced-depth pruning, leave losing-mate windows to the
	// searched moves. A static or null-move fail-high can otherwise mask a
	// shorter mate whose move order changed under the new pruning.
	allowEarlyCutoff := lmrDepthPrune == 0 || beta > -MATE_IN_MAX

	// Reverse futility pruning - if position is very good, return early.
	// A2a: extended from depth<=3 to depth<=7 with the margin gated on
	// improving (SF11 217*(d-improving), Ethereal/Weiss equivalents) — every
	// reference engine prunes harder when the eval is NOT trending up; the
	// ungated depth<=8 extension inflated sharp-position trees (probe-rejected).
	if allowEarlyCutoff && SearchToggles.RFP && !multiCutVerification && pruningDepth <= tuneRFPMaxDepth && !inCheck && beta-alpha == 1 {
		imp := 0
		if improving {
			imp = tuneRFPImproving
		}
		margin := REVERSE_FUTILITY_MARGIN * (pruningDepth - imp)
		// Use the learned correction before TT substitution, only for RFP.
		margin += wave2CorrMargin(rawStaticEval, corrStaticEval)
		if staticEval-margin >= beta {
			info.RFPPrunes++
			return staticEval - margin
		}
	}

	// Extended futility pruning. W1: reach extended from depth<=3 to depth<=8
	// (CounterGo prunes quiets this deep) with the CG-grounded margin
	// FUTILITY_MARGIN*(depth+improving). The improving term widens the margin
	// when the eval is trending up (prune less), mirroring the A2a RFP gate that
	// made the depth extension sound where the ungated A2 version inflated trees.
	if lmrDepthPrune == 0 && SearchToggles.Futility && depth <= FUTILITY_MAX_DEPTH && !inCheck && !isPV {
		imp := 0
		if improving {
			imp = tuneFutilityImproving
		}
		margin := FUTILITY_MARGIN * (depth + imp)
		if staticEval+margin <= alpha {
			futilityPrune = true
		}
	}

	if razor != 0 && !isPV && !inCheck && !inSingular && depth <= razorMaxDepth &&
		abs(alpha) < MATE_IN_MAX && abs(beta) < MATE_IN_MAX && staticEval+razorMargin*depth < alpha {
		// Qsearch starts at the same position and must not see this node's hash
		// as a repetition. Carry the main-search TT guard into this same-position
		// probe so only a searched fail-low can end the node above the threshold.
		info.RepStackLen = savedRepLen
		score := searchQuiescence(pos, alpha, alpha+1, ply, info, 0, allowTTCutoff)
		info.RepStackLen = repLen
		if info.Stopped {
			return stoppedSearchScore
		}
		if score <= alpha {
			return score
		}
	}

	// Null-move pruning at cut nodes only. C3 fix: the prior gate required a full
	// window (beta-alpha>1), but PVS scouts every non-PV node with a null window, so
	// NMP fired only on the PV spine — almost never. Gate on !isPV (every cut node) +
	// staticEval>=beta (standard soundness/efficiency guard) + canNull (no two null
	// moves in a row, replacing the implicit beta-alpha>1 brake). Zugzwang guard:
	// in pawn-only endgames passing can be best, so require non-pawn material.
	// W8: skip NMP when the TT says this node fails low (UpperBound with ttEval < beta).
	// NMP's "node is already >= beta" premise is contradicted there, so the null search
	// is wasted (CG + Ethereal converge on this guard; NullMoveTries should drop).
	// T12: restrict to true cut nodes. `!isPV` admits BOTH cut and all nodes -- in PVS an
	// all-node is expected to fail low, so NMP's "this node is already >= beta" premise is
	// wrong there and the null search is speculative work against the node's own expectation.
	// NMPAllNodes relaxes only the T12 restriction.
	if allowEarlyCutoff && SearchToggles.NullMove && !multiCutVerification && info.allowNullMove(alpha, beta) && !inCheck && pruningDepth >= NULL_MOVE_MIN_DEPTH && canNull && !isPV &&
		(cutNode || nmpAllNodes != 0) && staticEval >= beta &&
		(FailSoft == 0 || abs(beta) < MATE_IN_MAX) &&
		hasNonPawnMaterial(&pos.Board, pos.Turn()) &&
		!(ttHit && ttNodeType == UpperBound && ttEval < beta) {
		// Set lastMovePlayed to EmptyMove so children don't pick spurious
		// counter-move replies keyed on our own prior move.
		savedLast := info.history.GetLastMovePlayed()
		savedMove := info.MoveStack[ply]
		info.NullMoveTries++
		evalNull := info.evaluator.mustPrepareNull(pos)
		oldEP := pos.MakeNullMove()
		info.prefetchTT(pos)
		info.evaluator.mustPushMadeNull(pos, evalNull, oldEP)
		info.history.SetLastMovePlayed(EmptyMove)
		info.MoveStack[ply] = EmptyMove

		// Floor the null child depth at 0. At depth==NULL_MOVE_MIN_DEPTH (3) the
		// reduction depth-NULL_MOVE_R-1 = -1 trips the negative-depth guard and
		// verifies the null move with a raw static eval (tactically blind) instead
		// of quiescence; flooring routes it through qsearch like the depth>=4 path.
		nullDepth := depth - (NULL_MOVE_R + tuneNullMoveOffset + depth*100/tuneNullMoveDepthDivisor) // NMP reduction: tunable base NULL_MOVE_R (def 3 => R+1=4) + depth-scaling; CG/Ethereal/Weiss converge
		nullDepth -= nullSurplusReduction(staticEval, corrStaticEval, beta)
		if nullDepth < 0 {
			nullDepth = 0
		}
		savedCuckooStart := info.cuckooStart
		info.cuckooStart = info.RepStackLen
		score := -info.searchNullChild(pos, nullDepth, ply+1, -beta, -beta+1, !cutNode)
		info.cuckooStart = savedCuckooStart

		info.evaluator.mustPop()
		pos.UnMakeNullMove(oldEP)
		info.history.SetLastMovePlayed(savedLast)
		info.MoveStack[ply] = savedMove
		if info.Stopped {
			return stoppedSearchScore
		}

		if score >= beta {
			verifiedScore, verified := info.verifyNullCutoff(pos, pruningDepth, ply, beta, score, cutNode, savedRepLen)
			if info.Stopped {
				return stoppedSearchScore
			}
			if verified {
				info.NullMoveCutoffs++
				if FailSoft != 0 && abs(verifiedScore) < MATE_IN_MAX {
					return verifiedScore
				}
				return beta
			}
		}
	}

	// Acquire this invocation's reusable buffers from the frame pool (used by probcut
	// below and the main move loop). Allocate a separate frame if the pool is full.
	// IID and null search can reuse this slot until generation begins. Probcut,
	// singular verification and move searches must leave these live buffers alone.
	info.FrameDepth = frameIdx + 1
	var frame *searchFrame
	if frameIdx < len(info.Frames) {
		frame = &info.Frames[frameIdx]
	} else {
		frame = new(searchFrame)
	}

	// Probcut pruning: if a reduced-depth search at a higher beta fails high,
	// we can prune because the full search would likely also fail high
	probcutBeta := beta + 200
	if SearchToggles.Probcut && !inSingular && !isPV && !inCheck && depth >= 5 && abs(beta) < MATE_VALUE-100 &&
		((ProbCutV2 == 0 && FailSoft == 0) || (abs(beta) < MATE_IN_MAX && abs(probcutBeta) < MATE_IN_MAX)) {
		probcutDepth := depth - 3 // One capture followed by a depth-4 child search.

		// Generate into the reused frame buffer (NOT a per-node [256]Move that escapes
		// to the heap via the non-inlined GenerateMovesIntoBuffer — that was 34MB/run).
		capBuffer := frame.moveBuffer[:]
		capScores := frame.scores[:]
		capCount := 0
		if ProbCutV2 != 0 {
			if allowTTCutoff && ttHit && ttDepth >= int8(probcutDepth) && ttEval >= probcutBeta && (ttNodeType == Exact || ttNodeType == LowerBound) {
				info.ProbcutPrunes++
				return probcutCutoffScore(ttEval, probcutBeta, beta)
			}
			capCount = GenerateCapturesIntoBuffer(pos, capBuffer)
			for i, move := range capBuffer[:capCount] {
				capScores[i] = captureMVVLVAScore(move) + info.history.captureHistoryScore(move)/8
			}
		} else {
			tempCount := GenerateMovesIntoBuffer(pos, capBuffer)
			for i := 0; i < tempCount && capCount < 64; i++ {
				if capBuffer[i].IsCapture() {
					capBuffer[capCount] = capBuffer[i]
					capCount++
				}
			}
		}

		for i := 0; i < capCount; i++ {
			if ProbCutV2 != 0 {
				selectNextMove(capBuffer, capScores, capCount, i)
			}
			move := capBuffer[i]

			if ProbCutV2 != 0 {
				if staticExchangeEvaluation(pos, move) < probcutBeta-staticEval {
					continue
				}
			} else if !seeNonLosingByMVV(move) && staticExchangeEvaluation(pos, move) < 0 {
				continue
			}

			savedLast := info.history.GetLastMovePlayed()
			evalMove := info.evaluator.mustPrepareMove(pos, move)
			ep, tag, hc, _ := pos.MakeMove(move)
			info.prefetchTT(pos)
			if isInCheck(pos, move.MovingPiece().Color()) {
				pos.UnMakeMove(move, tag, ep, hc)
				continue
			}
			if !info.startChild() {
				pos.UnMakeMove(move, tag, ep, hc)
				return stoppedSearchScore
			}
			info.evaluator.mustPushMadeMove(pos, evalMove, move, tag, ep, hc)
			info.history.SetLastMovePlayed(move)
			info.MoveStack[ply] = move
			score := -quiescence(pos, -probcutBeta, -probcutBeta+1, ply+1, info)
			if info.Stopped {
				info.evaluator.mustPop()
				pos.UnMakeMove(move, tag, ep, hc)
				info.history.SetLastMovePlayed(savedLast)
				return stoppedSearchScore
			}

			if score >= probcutBeta {
				score = -alphaBetaPV(pos, depth-4, ply+1, -probcutBeta, -probcutBeta+1, false, true, !cutNode, info)
				if info.Stopped {
					info.evaluator.mustPop()
					pos.UnMakeMove(move, tag, ep, hc)
					info.history.SetLastMovePlayed(savedLast)
					return stoppedSearchScore
				}
			}

			info.evaluator.mustPop()

			pos.UnMakeMove(move, tag, ep, hc)
			info.history.SetLastMovePlayed(savedLast)

			if score >= probcutBeta {
				info.ProbcutPrunes++
				if ProbCutV2 != 0 {
					info.tt.Set(ttHash, move, scoreToTT(probcutNonMateScore(score, probcutBeta), ply), int8(probcutDepth), LowerBound, nodeTTPv)
				}
				return probcutCutoffScore(score, probcutBeta, beta)
			}
		}
	}

	// Singular extension detection
	// If we have a TT move that's clearly best, extend its search
	singularMove := EmptyMove
	if SearchToggles.Singular && ttHit && ttMove != EmptyMove && depth >= SINGULAR_DEPTH &&
		info.ExcludedMove == EmptyMove && // Not already in singular search
		(ttNodeType == Exact || ttNodeType == LowerBound) &&
		ttDepth >= int8(depth-tuneSingularTTDepthOffset) {
		singularMove = ttMove
	}

	// Use pseudo-legal moves for performance, check legality only when trying moves
	// (frame acquired above, before probcut, so all generation here is allocation-free).
	numMoves := GenerateMovesIntoBuffer(pos, frame.moveBuffer[:])
	moves := frame.moveBuffer[:numMoves]
	if numMoves == 0 {
		if inCheck {
			// Checkmate - distance from root is `ply` directly.
			mateDistance := ply
			if mateDistance > 1000 {
				mateDistance = 1000
			}
			return -MATE_VALUE + mateDistance
		}
		// Stalemate is a draw regardless of material balance. Scoring it -500
		// when "winning" breaks the zero-sum invariant — the opponent would read
		// the same drawn position as +500 and steer into it.
		return 0
	}

	// Score the generated moves in place, prioritizing the TT move and deferring
	// capture SEE. Select incrementally so a beta cutoff can skip the rest of the sort.
	// prev2 (our side's previous move, for follow-up history) is constant for the
	// whole node: [ply-2] belongs to a live ancestor suspended mid-loop.
	prev2 := EmptyMove
	if ply >= 2 {
		prev2 = info.MoveStack[ply-2]
	}
	prev4, prev6 := info.contPlies(ply)
	if T1104PriorBonus != 0 {
		info.priorBonusTTStack[ply] = ttMove
	}
	ordered := moves
	scores := frame.scores[:]
	// Every child restores this predecessor before the next sibling.
	savedLast := info.history.GetLastMovePlayed()
	orderedCount, ttIndex := info.history.scoreMovesIntoBuffer(moves, ply, savedLast, prev2, ttMove, ttHit, ordered, scores, pos, true, prev4, prev6)
	scores = scores[:orderedCount]
	info.MoveLoopNodes++
	if ttIndex >= 0 {
		info.TTMoveListed++
	}
	bestScore := -INFINITY
	bestMove := EmptyMove
	if cycleMove != EmptyMove {
		// The legal closing move guarantees a draw even if quiet pruning skips
		// it. Keep this path-dependent floor out of position-only TT entries.
		bestScore, bestMove = 0, cycleMove
	}
	legalTried := 0

	// Track quiet/capture moves searched for history penalization (reused frame buffers)
	searchedQuiets := frame.quiets[:]
	searchedQuietCount := 0
	searchedCaptures := frame.captures[:]
	searchedCaptureCount := 0
	completedHistoryQuietCount := 0

	// These pruning gates depend on the node, not on the moves it tries.
	pruneNonPV := !isPV && !inCheck
	lmp := pruneNonPV && SearchToggles.LMP && depth > 0 && depth < tuneLMPMaxDepth
	var lmpThreshold int
	if lmp {
		lmpThreshold = max(0, lmpThresholdFor(depth, improving))
	}
	seeCaptures := lmrDepthPrune == 0 && pruneNonPV && SearchToggles.SEEPrune && depth <= tuneSEECaptureDepth
	seeQuiets := lmrDepthPrune == 0 && pruneNonPV && SearchToggles.SEEPrune && depth <= tuneSEEQuietDepth
	quietSEEMargin := -tuneSEEQuietSlope * depth
	historyPrune := lmrDepthPrune == 0 && pruneNonPV && SearchToggles.HistPrune && depth <= tuneHistoryPruneDepth
	// Material and history margins are for ordinary scores. A mate window
	// needs quiet threats too, including moves that shorten a known mate.
	pruneAtLMRDepth := lmrDepthPrune != 0 && pruneNonPV &&
		alpha < MATE_IN_MAX && beta > -MATE_IN_MAX &&
		(SearchToggles.Futility || SearchToggles.SEEPrune || SearchToggles.HistPrune)
	reduceQuiets := SearchToggles.LMR && depth >= LMR_FULL_DEPTH && !inCheck
	cutExtra := 0
	if cutNode {
		cutExtra = lmrCutNode
	}
	quietExtra := cutExtra
	if lmrTTCapture != 0 && ttMove.IsCapture() {
		quietExtra++
	}
	childPly := ply + 1
	baseChildDepth := depth - 1
	maxNodeDepth := depth + 1
	if T1104_SINGULAR_DOUBLE != 0 {
		maxNodeDepth++
	}
	maxNextDepth := info.RootDepth - childPly + EXTENSION_BUDGET

	capturesScored := false // lazySEE: real capture scores not yet materialized
	for oi := 0; oi < orderedCount; oi++ {
		// Deferred selection sort: pull the next-best move into ordered[oi]. Doing this
		// per-iteration (rather than fully up front) skips the sort tail after a cutoff.
		if oi == 0 && ttIndex >= 0 {
			// The TT move carries the unique top score (100000), so selectNextMove(oi=0)
			// would scan the whole list only to find it. Swap it to the front in O(1) — the
			// identical result — skipping that O(n) scan on the ~88% of nodes that cut on the
			// TT move (node-identical: verified by scripts/nodecheck.sh).
			if ttIndex != 0 {
				ordered[0], ordered[ttIndex] = ordered[ttIndex], ordered[0]
				scores[0], scores[ttIndex] = scores[ttIndex], scores[0]
			}
		} else {
			// The first selection after the TT swap also finalizes lazy SEE.
			var best int
			if !capturesScored {
				best = materializeCaptureScores(ordered, scores, oi, pos)
				capturesScored = true
			} else {
				best = selectNextMoveKey(scores[oi:])
			}
			selectNextMoveByKey(ordered, scores, oi, best)
		}
		move := ordered[oi]
		isCapture := move.IsCapture()
		isQuiet := !isCapture && move.PromoType() == NoType

		// Skip excluded move at the singular verification root only (ply-scoped so
		// a coincidentally-identical move deeper in the verification subtree isn't
		// also skipped).
		if inSingular && move == info.ExcludedMove {
			continue
		}

		// Check time before evaluating each move (now cheap to call). A stopped node
		// returns like every other stop site: its partial result must not reach the
		// TT or correction history.
		if info.checkSearchTime(depth, timeCheckActiveSearch) {
			info.Stopped = true
			return stoppedSearchScore
		}

		// Futility pruning - skip quiet moves if position is hopeless (but never prune
		// the TT move or ANY promotion — a promotion is forcing and material-changing, beyond any
		// futility margin, so the "this quiet move can't reach alpha" premise is false).
		// legalTried > 0 guard (F1): never prune before a single legal move has been
		// searched, else a node whose every move is futile prunes them all, hits
		// legalTried==0, and returns 0 (false stalemate) instead of the true fail-low.
		// W1 exemptions: never futility-prune killers or the counter-move. At the
		// d3 reach these rarely mattered, but extending to d8 prunes quiet
		// maneuvering moves that hold alpha on closed positions — pruning a killer/
		// counter there fails the node low and triggers a re-search (the closed-
		// position tree inflation the EBF probe flagged). Keep searching them.
		if futilityPrune && isQuiet && move != ttMove && legalTried > 0 &&
			!info.history.IsKillerMove(move, ply) && move != info.history.GetCounterMove(savedLast) {
			info.FutilityPrunes++
			continue
		}

		// Late Move Pruning (LMP) - skip very late quiet moves at low depths
		// Only apply in non-PV nodes, not in check, and for quiet moves
		if lmp && isQuiet && move != ttMove && legalTried > lmpThreshold {
			info.LMPPrunes++
			continue
		}

		// Estimate the scout reduction using this move's legal ordinal if it
		// survives pruning and legality. Preserve checks, promotions and moves
		// that could escape a forced loss before applying the wider gates.
		capReduction, quietReduction := -1, -1 // Negative means the estimate is still needed.
		if pruneAtLMRDepth && legalTried > 0 && bestScore > -MATE_IN_MAX &&
			move != ttMove && move.PromoType() == NoType && !wave2GivesCheck(&pos.Board, move) {
			moveNumber := legalTried + 1
			if isQuiet {
				histScore := info.history.GetHistoryScore(move, savedLast, prev2, prev4, prev6)
				killer := info.history.IsKillerMove(move, ply)
				lmrDepth := depth
				if reduceQuiets && moveNumber > LMR_MOVE_THRESHOLD {
					quietReduction = quietMoveReduction(depth, moveNumber, isPV, improving, histScore, nodeTTPv, killer, quietExtra, cutNode)
					lmrDepth -= quietReduction
				}
				if SearchToggles.Futility && lmrDepth <= tuneLMRFutilityDepth &&
					!killer && move != info.history.GetCounterMove(savedLast) {
					marginDepth := lmrDepth
					if improving {
						marginDepth += tuneFutilityImproving
					}
					margin := max(0, FUTILITY_MARGIN*marginDepth+histScore/tuneLMRFutilityHistDivisor)
					if staticEval+margin <= alpha {
						info.FutilityPrunes++
						continue
					}
				}
				if SearchToggles.SEEPrune && move.MovingPiece().Type() != King &&
					staticExchangeEvaluation(pos, move) < -tuneLMRQuietSEESlope*lmrDepth*lmrDepth {
					info.SEEQuietPrunes++
					continue
				}
				if SearchToggles.HistPrune && lmrDepth <= tuneLMRHistoryPruneDepth &&
					legalTried > tuneHistoryPruneMoves && histScore < -tuneLMRHistoryPruneSlope*lmrDepth {
					info.HistPrunes++
					continue
				}
			} else if SearchToggles.SEEPrune && move.MovingPiece().Type() != King && !seeNonLosingByMVV(move) {
				history := info.history.captureHistoryScore(move)
				capReduction = lmrCaptureReduction(pos, move, history, depth, moveNumber, isPV, improving, nodeTTPv, cutExtra)
				lmrDepth := depth - capReduction
				margin := max(0, tuneLMRCaptureSEESlope*lmrDepth+history/tuneLMRCaptureSEEHistDivisor)
				if staticExchangeEvaluation(pos, move) < -margin {
					info.SEECapPrunes++
					continue
				}
			}
		}

		// SEE pruning for bad captures in main search
		// Skip obviously losing captures at low depths (not in PV, not TT move).
		// legalTried > 0 guard (F1): never prune before one legal move is searched.
		if seeCaptures && isCapture && move != ttMove && legalTried > 0 {
			// Skip the full swap when the capture is provably non-losing (SEE >= 0 > -100).
			if !seeNonLosingByMVV(move) && staticExchangeEvaluation(pos, move) < -tuneSEECaptureThreshold { // losing more than a pawn
				info.SEECapPrunes++
				continue
			}
		}

		// SEE pruning of QUIET moves: at shallow depth, skip a quiet move whose
		// piece can be captured on its destination for a net material loss (a
		// "soft hang"). Threshold scales with depth so deeper nodes prune only
		// larger losses. Exclude the TT move, promotions (tactical), and king
		// moves — the king's infinite SEE weight poisons the swap, and a pinned
		// enemy "attacker" of a king square may not be a legal capture.
		if seeQuiets && isQuiet && move != ttMove && legalTried > 0 {
			if mp := move.MovingPiece(); mp != WhiteKing && mp != BlackKing {
				if staticExchangeEvaluation(pos, move) < quietSEEMargin {
					info.SEEQuietPrunes++
					continue
				}
			}
		}

		// History pruning: skip quiet moves with very bad history at low depths
		if historyPrune && isQuiet && move != ttMove {
			histScore := info.history.GetHistoryScore(move, savedLast, prev2, prev4, prev6)
			if histScore < -tuneHistoryPruneThreshold && legalTried > tuneHistoryPruneMoves { // Very bad history and not early move
				info.HistPrunes++
				continue
			}
		}

		// MakeMove alone cannot validate castling: its rook relocation can shield an
		// attack on the king's original square. Validate the complete path first.
		if move.IsCastle() && !isLegalCastle(pos, move) {
			continue
		}

		if T1104_LMR_CAPTURES != 0 && !inCheck && isCapture && capReduction < 0 {
			capReduction = lmrCaptureReduction(pos, move, info.history.captureHistoryScore(move), depth, legalTried+1, isPV, improving, nodeTTPv, cutExtra)
		}
		checkExtensionAllowed := true
		if CheckExtSEE != 0 && depth > 1 && wave2GivesCheck(&pos.Board, move) {
			checkExtensionAllowed = staticExchangeEvaluation(pos, move) >= 0
		}
		evalMove := info.evaluator.mustPrepareMove(pos, move)
		ep, tag, hc, _ := pos.MakeMove(move)
		info.prefetchTT(pos)
		movingColor := move.MovingPiece().Color()
		if isInCheck(pos, movingColor) {
			pos.UnMakeMove(move, tag, ep, hc)
			continue
		}
		info.evaluator.mustPushMadeMove(pos, evalMove, move, tag, ep, hc)
		info.history.SetLastMovePlayed(move)
		info.MoveStack[ply] = move
		legalTried++

		// Track quiet moves for history penalization
		if isQuiet && searchedQuietCount < 64 {
			searchedQuiets[searchedQuietCount] = move
			searchedQuietCount++
		}
		if h1NewHistoryProducer && h1QuietMove(move) {
			h1AppendCompletedQuiet(&frame.completedHistoryQuiets, &completedHistoryQuietCount, move)
		}
		// Track captures for capture-history penalization
		if isCapture && searchedCaptureCount < 64 {
			searchedCaptures[searchedCaptureCount] = move
			searchedCaptureCount++
		}

		// Refined Check Extension logic - balance tactical strength with performance.
		// givesCheck == "is the side now to move in check" == exactly what makeMoveHelper
		// already computed and cached in the InCheck tag (position.go:263), so read the
		// cached tag instead of rescanning the board (N2, node-identical).
		givesCheck := pos.IsInCheck()

		// Compute next depth with check extension
		nextDepth := baseChildDepth
		if givesCheck && depth > 1 && checkExtensionAllowed {
			nextDepth++
			info.CheckExtensions++
			info.ExtensionPlies++
		}

		// A9: recapture extension REMOVED (probe). It was NGN's #1 extension source
		// (~14-19K/400K nodes); Counter 3.8 (2994 CCRL) ships none. Trimming it is a
		// simplification + tree-size cut; gated at [-5,0] non-regression on the cloud.
		// (savedLast is still read by the singular extension below.)

		// Passed pawn extension: extend an actually-passed pawn pushed to the rank ONE
		// step from promotion (7th for White, 2nd for Black). Was 6th/7th rank, but the
		// 6th-rank half still extended quiet endgame pawn shuffles that storm the eg tree
		// (autopsy) without being immediate promotion threats; the real tactical urgency
		// is the about-to-queen push. pos is post-MakeMove, so the pushed pawn sits on its
		// destination; it is passed iff its front span is clear of enemy pawns.
		if move.MovingPiece().Type() == Pawn && !isCapture {
			dest := int(move.Destination())
			destRank := dest / 8
			color := move.MovingPiece().Color()
			if (color == White && destRank >= 6) || (color == Black && destRank <= 1) {
				var oppPawns uint64
				if color == White {
					oppPawns = pos.Board.PieceOccupancy(BlackPawn)
				} else {
					oppPawns = pos.Board.PieceOccupancy(WhitePawn)
				}
				if passedPawnFrontSpan[color][dest]&oppPawns == 0 && nextDepth+1 <= depth {
					nextDepth++
					info.PassedPawnExtensions++
					info.ExtensionPlies++
				}
			}
		}

		// Singular Extension: extend if this move is clearly the best
		if move == singularMove && singularMove != EmptyMove {
			// Unmake to do singular search at the parent position.
			// Restore lastMove to savedLast so the singular search (which is
			// evaluating other replies from the parent node) sees the correct
			// predecessor.
			info.evaluator.mustPop()
			pos.UnMakeMove(move, tag, ep, hc)
			info.history.SetLastMovePlayed(savedLast)

			singularBeta := int(ttEval) - (SINGULAR_MARGIN*depth)/tuneSingularMarginDivisor // singular margin: tunable base SINGULAR_MARGIN (def 64 => 2*depth) depth-scaled; CG/Ethereal/Weiss converge here
			info.SingularTries++
			info.ExcludedMove = singularMove
			info.ExcludedPly = ply           // the verification re-searches THIS node's position
			singularDepth := (depth - 1) / 2 // singular-margin: half-depth verification (was depth-4), convergent
			if singularDepth < 1 {
				singularDepth = 1
			}
			// The verification search re-enters alphaBetaPV on the SAME (parent)
			// position with the singular move excluded. Hide this node's own
			// repetition-stack entry so the re-entry doesn't match its own hash
			// and bail out with a bogus draw (0) before doing any work.
			info.RepStackLen = savedRepLen
			singularScore := alphaBetaPV(pos, singularDepth, ply, singularBeta-1, singularBeta, false, true, cutNode, info)
			info.RepStackLen = repLen
			info.ExcludedMove = EmptyMove
			if info.Stopped {
				return stoppedSearchScore
			}
			if multiCut != 0 && singularScore >= singularBeta && singularBeta >= beta {
				// The move is still unmade. The alternative already proved the cutoff.
				info.history.SetLastMovePlayed(savedLast)
				return singularBeta
			}

			// Re-make our move and restore the global to it for children.
			// The verification re-entry ran at this same ply and overwrote
			// MoveStack[ply] with its own moves; restore ours.
			ep, tag, hc, _ = pos.MakeMove(move)
			info.prefetchTT(pos)
			info.evaluator.mustPushMadeMove(pos, evalMove, move, tag, ep, hc)
			info.history.SetLastMovePlayed(move)
			info.MoveStack[ply] = move
			if T1104PriorBonus != 0 {
				info.priorBonusTTStack[ply] = ttMove
			}

			if extension := singularExtension(singularScore, singularBeta, isPV); extension > 0 {
				nextDepth += extension
				info.SingularExtensions++
				info.ExtensionPlies += uint64(extension)
			} else if multiCut != 0 {
				reduction := 0
				if cutNode {
					reduction = multiCutCutReduction
				}
				if ttEval >= beta {
					reduction = max(reduction, multiCutTTReduction)
				}
				nextDepth = max(0, nextDepth-reduction)
			} else if !isPV && ttEval >= beta {
				// Preserve the existing W-SE2 reduction when MultiCut is off.
				nextDepth--
			}
		}

		if nextDepth > maxNodeDepth {
			nextDepth = maxNodeDepth
		}

		// Per-path extension budget (anti-explosion). The per-node guardrail above
		// caps a single node, but a check extension only RESTORES the decrement
		// (nextDepth == depth), so a non-decaying checking line keeps depth flat and
		// can recurse toward MaximumDepth (the seldepth-111, ~20x-node explosion).
		// Bound the CUMULATIVE net extension on this root-to-leaf path: the child's
		// extensions == nextDepth + (ply+1) - RootDepth, so cap nextDepth to keep that
		// <= EXTENSION_BUDGET. Once the budget is spent, checks decrement normally and
		// the line terminates. Generous enough to leave normal tactical search
		// untouched (verified node-identical on Kiwipete d10-12), finite enough that
		// the C4/C5 LMR-rescan vectors can no longer recurse without bound.
		if nextDepth > maxNextDepth {
			nextDepth = maxNextDepth
			info.ExtBudgetClamps++
		}

		var score int
		appliedExtension := 0
		availableExtension := max(0, nextDepth-baseChildDepth)
		if !info.startChild() {
			info.evaluator.mustPop()
			pos.UnMakeMove(move, tag, ep, hc)
			info.history.SetLastMovePlayed(savedLast)
			return stoppedSearchScore
		}

		// Enhanced Principal Variation Search (PVS) with PV-node optimization
		if legalTried == 1 {
			// First move: search with full window and PV flag
			appliedExtension = availableExtension
			score = -alphaBetaPV(pos, nextDepth, childPly, -beta, -alpha, isPV, true, !isPV && !cutNode, info)
		} else {
			// Non-first moves: enhanced PVS with PV-aware reductions

			// PV-aware Late Move Reductions count only legal moves.
			reduction := 0
			if reduceQuiets && legalTried > LMR_MOVE_THRESHOLD && isQuiet && !givesCheck {
				reduction = quietReduction
				if reduction < 0 {
					histScore := info.history.GetHistoryScore(move, savedLast, prev2, prev4, prev6)
					reduction = quietMoveReduction(depth, legalTried, isPV, improving, histScore, nodeTTPv, info.history.IsKillerMove(move, ply), quietExtra, cutNode)
				}
				// Track LMR usage
				if reduction > 0 {
					info.LMRReductions++
					info.LMRPliesSum += uint64(reduction)
				}
			}

			if capReduction > 0 && !givesCheck {
				info.LMRCaptureReductions++
				reduction = capReduction
				info.LMRReductions++
				info.LMRPliesSum += uint64(reduction)
			}

			scoutDepth := baseChildDepth
			if LateExt != 0 {
				scoutDepth = nextDepth
				appliedExtension = availableExtension
			}
			reducedDepth := scoutDepth - reduction

			// Search with null window first (not PV)
			info.NullWindowScouts++
			if info.scoutDepthObserver != nil {
				info.scoutDepthObserver(move, ply, legalTried, reducedDepth, isPV, givesCheck)
			}
			score = -alphaBetaPV(pos, reducedDepth, childPly, -alpha-1, -alpha, false, true, true, info)
			if info.Stopped {
				info.evaluator.mustPop()
				pos.UnMakeMove(move, tag, ep, hc)
				info.history.SetLastMovePlayed(savedLast)
				return stoppedSearchScore
			}

			// LMR re-search (C4): a reduced search that beats alpha may have
			// under-counted the move, so re-verify it at full depth with the null
			// window. This must NOT be gated by score<beta — in a non-PV node
			// beta==alpha+1, so that guard was never satisfiable and reduced fail-highs
			// went unverified in most of the tree. The per-path extension budget
			// bounds the check recursion this re-search opens.
			if reduction > 0 && score > alpha {
				info.LMRReSearches++
				verifyDepth := lmrVerificationDepth(nextDepth, depth, ply, info.RootDepth, score, bestScore, alpha)
				appliedExtension = max(appliedExtension, min(availableExtension, verifyDepth-baseChildDepth))
				score = -alphaBetaPV(pos, verifyDepth, childPly, -alpha-1, -alpha, false, true, !cutNode, info)
				if info.Stopped {
					info.evaluator.mustPop()
					pos.UnMakeMove(move, tag, ep, hc)
					info.history.SetLastMovePlayed(savedLast)
					return stoppedSearchScore
				}
			}
			// PVS full-window re-search: only a PV node has a window wider than the null
			// window, so only there does an in-window score need its exact value.
			if isPV && score > alpha && score < beta {
				info.PVReSearches++
				appliedExtension = availableExtension
				score = -alphaBetaPV(pos, nextDepth, childPly, -beta, -alpha, isPV, true, false, info)
				if info.Stopped {
					info.evaluator.mustPop()
					pos.UnMakeMove(move, tag, ep, hc)
					info.history.SetLastMovePlayed(savedLast)
					return stoppedSearchScore
				}
			}
		}
		info.AppliedExtensionPlies += uint64(appliedExtension)

		info.evaluator.mustPop()

		pos.UnMakeMove(move, tag, ep, hc)
		// Restore predecessor for the next sibling (and for the caller if we
		// return via a beta cutoff or loop exit below).
		info.history.SetLastMovePlayed(savedLast)
		if info.Stopped {
			return stoppedSearchScore
		}
		if !info.countLegacyNode() {
			return stoppedSearchScore
		}

		if score > bestScore {
			bestScore = score
			bestMove = move
		}

		if score >= beta {
			if h1NewHistoryProducer {
				info.history.updatePawnQuiets(pos,
					h1CompletedQuiets(&frame.completedHistoryQuiets, completedHistoryQuietCount),
					bestMove, depth, incomingAlpha, bestScore)
				info.history.h1UpdateCompletedNode(
					h1CompletedQuiets(&frame.completedHistoryQuiets, completedHistoryQuietCount),
					bestMove,
					savedLast,
					prev2,
					depth,
					incomingAlpha,
					bestScore,
					prev4, prev6,
				)
			}
			info.BetaCutoffs++
			if legalTried == 1 {
				info.FirstMoveCutoffs++
			}
			// EBF-attribution: cut-index histogram, depth bands, and cut-move class.
			// Classified BEFORE the killer/counter updates below so the labels read
			// the tables as ordering saw them (still approximate — child searches
			// mutate them — exact for TT/capture/promo).
			switch {
			case legalTried <= 3:
				info.CutIdxHist[legalTried-1]++
			case legalTried <= 7:
				info.CutIdxHist[3]++
			default:
				info.CutIdxHist[4]++
			}
			info.CutTriedSum += uint64(legalTried)
			db := depthBand(depth)
			info.BcutBand[db]++
			if legalTried == 1 {
				info.FmcBand[db]++
			}
			var cutClass int
			switch {
			case ttHit && move == ttMove:
				cutClass = 0
				info.CutByTT++
			case isCapture:
				cutClass = 1
				info.CutByCapture++
			case move.PromoType() != NoType:
				cutClass = 2
				info.CutByPromo++
			case info.history.IsKillerMove(move, ply):
				cutClass = 3
				info.CutByKiller++
			case move == info.history.GetCounterMove(savedLast):
				cutClass = 4
				info.CutByCounter++
			default:
				cutClass = 5
				info.CutByQuietHist++
			}
			// Among NON-first cutoffs (the ordering misses), record what class
			// of move actually deserved to be first, by how late it landed.
			// Diagnostic only — never read by search (node-identity preserved).
			if legalTried >= 2 {
				band := 2
				if legalTried == 2 {
					band = 0
				} else if legalTried == 3 {
					band = 1
				}
				info.CutMissByClass[cutClass][band]++
			}
			// Policy 00/01 retain cutoff-only gravity history. Policy 10/11 has
			// already applied the completed-winner response exactly once above.
			info.history.updateLowPly(move, ply, depth)
			if !h1NewHistoryProducer {
				info.history.UpdateHistoryTable(move, savedLast, prev2, depth, prev4, prev6)
			}
			// Update killer moves for quiet moves that cause beta cutoffs
			info.history.UpdateKillerMoves(move, ply)
			// Counter move: the cutoff move is a good reply to savedLast,
			// the move that actually brought us into this node.
			info.history.UpdateCounterMove(move, savedLast)

			// Penalize all quiet moves that were tried but didn't cause the cutoff
			if !h1NewHistoryProducer {
				for i := 0; i < searchedQuietCount; i++ {
					quietMove := searchedQuiets[i]
					if quietMove != move {
						info.history.PenalizeHistoryTable(quietMove, savedLast, prev2, depth, prev4, prev6)
					}
				}
			}

			// Capture history: reward a cutting capture, penalize tried captures that
			// didn't cut (whether the cutoff move was a capture or a quiet).
			if isCapture {
				info.history.UpdateCaptureHistory(move, depth)
			}
			for i := 0; i < searchedCaptureCount; i++ {
				if searchedCaptures[i] != move {
					info.history.PenalizeCaptureHistory(searchedCaptures[i], depth)
				}
			}

			// Learn the pawn-structure + non-pawn + minor corrections from this fail-high before returning.
			info.updateCorrections(pos, previous, corrIdx, nonPawnCorrIdx, minorCorrIdx, corrStaticEval, bestScore, beta, depth, bestMove, inCheck, LowerBound)

			// Store in transposition table as Lower Bound (Cut-Node). Skip at the
			// singular verification root: its result is a move-excluded search and
			// would corrupt the real entry for this position.
			if !inSingular {
				info.tt.Set(ttHash, move, scoreToTT(score, ply), int8(depth), LowerBound, nodeTTPv)
			}
			return score
		}

		if score > alpha {
			alpha = score
		}
	}

	// Check for checkmate/stalemate: no legal moves were found
	if legalTried == 0 {
		if multiCutVerification {
			// Excluding the only legal move does not establish a draw or a cutoff.
			return origAlpha
		}
		if inCheck {
			// Checkmate - distance from root is `ply` directly.
			mateDistance := ply
			if mateDistance > 1000 {
				mateDistance = 1000
			}
			return -MATE_VALUE + mateDistance
		}
		// Stalemate is a draw
		return 0
	}

	if h1NewHistoryProducer && !info.Stopped {
		info.history.updatePawnQuiets(pos,
			h1CompletedQuiets(&frame.completedHistoryQuiets, completedHistoryQuietCount),
			bestMove, depth, incomingAlpha, bestScore)
		info.history.h1UpdateCompletedNode(
			h1CompletedQuiets(&frame.completedHistoryQuiets, completedHistoryQuietCount),
			bestMove,
			info.history.GetLastMovePlayed(),
			prev2,
			depth,
			incomingAlpha,
			bestScore,
			prev4, prev6,
		)
	}

	// A restricted singular search cannot establish that every reply fails low.
	if T1104PriorBonus != 0 && !inSingular {
		info.rewardPriorQuiet(depth, ply, incomingAlpha, bestScore)
	}

	// Classify the completed search before learning or storing its bound.
	var nodeType NodeType
	if bestScore <= origAlpha {
		// No move improved alpha - Upper Bound (All-Node)
		nodeType = UpperBound
		info.AllNodes++
		info.AllTriedSum += uint64(legalTried)
	} else {
		// Best move improved alpha - Exact (PV-Node)
		nodeType = Exact
		info.PVNodesExact++
	}
	// Learn the pawn-structure + non-pawn + minor corrections from the completed search of this node.
	// A fail-low with one move excluded is not an upper bound for the ordinary
	// position. Fail-high learning above remains valid: a restricted lower
	// bound is also a lower bound for the full move set.
	if !inSingular {
		info.updateCorrections(pos, previous, corrIdx, nonPawnCorrIdx, minorCorrIdx, corrStaticEval, bestScore, beta, depth, bestMove, inCheck, nodeType)
	}

	// Skip the store at the singular verification root (move-excluded result must
	// not overwrite the real entry for this position).
	if !inSingular && (cycleMove == EmptyMove || bestScore > 0) {
		info.tt.Set(ttHash, bestMove, scoreToTT(bestScore, ply), int8(depth), nodeType, nodeTTPv)
	}
	return bestScore
}

// depthBand buckets remaining depth for the EBF-attribution counters:
// 0: d1-2, 1: d3-5, 2: d6-9, 3: d10+.
func depthBand(depth int) int {
	switch {
	case depth <= 2:
		return 0
	case depth <= 5:
		return 1
	case depth <= 9:
		return 2
	}
	return 3
}

func quiescence(pos *Position, alpha int, beta int, ply int, info *SearchInfo) int {
	return quiescenceWithDepth(pos, alpha, beta, ply, info, 0)
}

// appendQuietPromotions appends the four non-capturing promotion variants for
// each pawn with an empty promotion square. It is deliberately pseudo-legal:
// qsearch's existing MakeMove/isInCheck gate remains the sole legality policy.
// This avoids full move generation at every qnode while retaining all promotions.
func appendQuietPromotions(pos *Position, moves []Move) int {
	occupied := pos.Board.WhiteOccupancy() | pos.Board.BlackOccupancy()
	pawns, step, piece := pos.Board.PieceOccupancy(WhitePawn)&RankMasks[Rank7], 8, WhitePawn
	if pos.Turn() == Black {
		pawns, step, piece = pos.Board.PieceOccupancy(BlackPawn)&RankMasks[Rank2], -8, BlackPawn
	}
	n := 0
	for pawns != 0 {
		from := Square(bits.TrailingZeros64(pawns))
		to := Square(int(from) + step)
		if occupied&SquareMask[int(to)] == 0 {
			for _, promo := range [...]PieceType{Queen, Rook, Bishop, Knight} {
				moves[n] = NewMove(from, to, piece, NoPiece, promo, 0)
				n++
			}
		}
		pawns &^= SquareMask[int(from)]
	}
	return n
}

func quiescenceWithDepth(pos *Position, alpha int, beta int, ply int, info *SearchInfo, qDepth int) int {
	return searchQuiescence(pos, alpha, beta, ply, info, qDepth, true)
}

func searchQuiescence(pos *Position, alpha int, beta int, ply int, info *SearchInfo, qDepth int, allowTTCutoff bool) int {
	info.recordChildEntry()
	if ply > info.SelDepth {
		info.SelDepth = ply
	}
	if ply >= MaximumDepth {
		return info.evaluator.searchStaticEval(pos)
	}

	if info.shouldStopForControl(NodeCountOnce == 0) {
		info.Stopped = true
		return stoppedSearchScore
	}
	// Capture/evasion trees can run for many nodes without returning to the
	// main search. They must observe the clock too; depth 0 checks the hard
	// tournament deadline without applying an iteration's soft stop.
	if info.checkSearchTime(0, timeCheckActiveSearch) {
		info.Stopped = true
		return stoppedSearchScore
	}

	hash := pos.Hash()
	if score, drawn := searchDrawScore(pos, ply, hash, info); drawn {
		return score
	}
	allowTTCutoff = allowTTCutoff && (QPVTTCut == 0 || beta-alpha <= 1)
	cycleMove := cuckooRepetitionMove(pos, ply, alpha, hash, info)
	if cycleMove != EmptyMove {
		alpha = 0
		if alpha >= beta {
			return alpha
		}
	}
	inCheck := pos.IsInCheck()

	// qDepth bounds only the optional quiet-check layer, never captures.
	// Qsearch lower bounds share depth-0 TT entries, so a capture-only cap here
	// would let a shorter search certify a bound for a later, longer one.
	// TT cutoff probe. Qsearch is depth 0; any cached entry at depth >= 0
	// covers us (main search stores at depth >= 1 only). Mate scores need
	// converting from node-relative TT encoding back to root-relative.
	// Also keep ttMove for move ordering even when no cutoff is taken.
	// The extra choices change the depth-0 bound. Isolate their entries from
	// capture-only descendants, and retain the ordinary hash move for ordering.
	qchecks := W2QChecks == 1 && qDepth == 0 && !inCheck
	ttHash := info.ttKey(hash, pos.HalfMoveClock)
	ttMove, ttEvalRaw, _, ttNodeType, ttHit, ttPvEntry := info.tt.Get(ttHash)
	if qchecks {
		// Preserve exactly the ordinary noisy ordering hint even if the
		// enhanced entry's best move is a quiet check.
		ttHash ^= wave2QChecksTTKey
		_, ttEvalRaw, _, ttNodeType, ttHit, ttPvEntry = info.tt.Get(ttHash)
	}
	info.QTTProbes++
	if ttHit && (cycleMove == EmptyMove || scoreFromTT(ttEvalRaw, ply) >= 0) {
		info.QTTHits++
		if allowTTCutoff {
			ttEval := scoreFromTT(ttEvalRaw, ply)
			switch ttNodeType {
			case Exact:
				info.QTTCutoffs++
				return ttEval
			case LowerBound:
				if ttEval >= beta {
					info.QTTCutoffs++
					return ttEval
				}
			case UpperBound:
				if ttEval <= alpha {
					info.QTTCutoffs++
					return ttEval
				}
			}
		}
	}

	info.QNodes++
	if !info.countLegacyNode() {
		return stoppedSearchScore
	}

	// Reusable move buffer from the recursion-frame pool (docs/10 T1b): replaces the
	// per-qnode stack `[256]Move` that escaped via the non-inlined GenerateMovesIntoBuffer
	// (~7GB allocated/search here, 96.9% of all search allocs). Indexed by the FrameDepth
	// counter so the in-check buffer survives the recursive qsearch call; stack fallback on
	// pool exhaustion. Only `moveBuffer` is needed here — the in-check and stalemate-probe
	// branches are mutually exclusive per call, and `captures [64]Move` below stays on the
	// stack (inlined copy, never escaped).
	qframeIdx := info.FrameDepth
	info.FrameDepth++
	// Checks and evasions can repeat even though ordinary captures cannot.
	// Preserve the caller's stack length on every return, including cutoffs.
	savedRepLen := info.RepStackLen
	if info.RepStackLen < len(info.RepStack) {
		info.RepStack[info.RepStackLen] = hash
		info.RepStackLen++
	}
	defer func() { info.FrameDepth--; info.RepStackLen = savedRepLen }()
	var qframe *searchFrame
	if info.Frames != nil && qframeIdx < len(info.Frames) {
		qframe = &info.Frames[qframeIdx]
	} else {
		qframe = new(searchFrame)
	}

	// In-check branch: must search all evasions, stand-pat is illegal here.
	if inCheck {
		moveBuffer := qframe.moveBuffer[:]
		moveCount := GenerateMovesIntoBuffer(pos, moveBuffer)
		scores := qframe.scores[:moveCount]

		// Move ttMove to the front if it's among the legal moves. Cheap O(n)
		// pass that pays off when the TT suggestion produces an early cutoff.
		if QEvasionOrder != 0 {
			previous, prev2 := EmptyMove, EmptyMove
			if ply > 0 {
				previous = info.MoveStack[ply-1]
			}
			if ply >= 2 {
				prev2 = info.MoveStack[ply-2]
			}
			prev4, prev6 := info.contPlies(ply)
			info.history.scoreMovesIntoBuffer(moveBuffer[:moveCount], ply, previous, prev2, ttMove, ttHit, moveBuffer, scores, pos, false, prev4, prev6)
		} else if ttMove != EmptyMove {
			for i := 0; i < moveCount; i++ {
				if moveBuffer[i] == ttMove {
					moveBuffer[0], moveBuffer[i] = moveBuffer[i], moveBuffer[0]
					break
				}
			}
		}

		bestScore := -INFINITY
		if cycleMove != EmptyMove {
			bestScore = 0
		}
		legalMoves := 0

		for i := 0; i < moveCount; i++ {
			if QEvasionOrder != 0 {
				selectNextMove(moveBuffer, scores, moveCount, i)
			}
			move := moveBuffer[i]
			if move.IsCastle() && !isLegalCastle(pos, move) {
				continue
			}
			evalMove := info.evaluator.mustPrepareMove(pos, move)
			ep, tag, hc, _ := pos.MakeMove(move)
			info.prefetchTT(pos)
			if isInCheck(pos, move.MovingPiece().Color()) {
				pos.UnMakeMove(move, tag, ep, hc)
				continue
			}
			if !info.startChild() {
				pos.UnMakeMove(move, tag, ep, hc)
				return stoppedSearchScore
			}
			info.evaluator.mustPushMadeMove(pos, evalMove, move, tag, ep, hc)
			legalMoves++

			if T1104CorrMore != 0 || QEvasionOrder != 0 {
				info.MoveStack[ply] = move
			}
			score := -searchQuiescence(pos, -beta, -alpha, ply+1, info, qDepth+1, true)
			info.evaluator.mustPop()
			pos.UnMakeMove(move, tag, ep, hc)
			if info.Stopped {
				return stoppedSearchScore
			}

			if score > bestScore {
				bestScore = score
			}
			if score >= beta {
				info.QBetaCutoffs++
				return failHighScore(score, beta)
			}
			if score > alpha {
				alpha = score
			}
		}

		if legalMoves == 0 {
			// Checkmate at this node — distance from root is `ply` directly.
			// Earlier code used info.Depth + qDepth, which was wrong because
			// info.Depth is the last completed iteration depth, not the current
			// search distance.
			return -MATE_VALUE + ply
		}

		return bestScore
	}

	// A legal pawn push settles the probe without full move generation.
	if QNoStalemate == 0 {
		info.QStalemateProbes++
		if !hasLegalPawnPush(pos) {
			moveBuffer := qframe.moveBuffer[:]
			moveCount := GenerateMovesIntoBuffer(pos, moveBuffer)
			hasLegalMove := false
			for i := 0; i < moveCount && !hasLegalMove; i++ {
				move := moveBuffer[i]
				if move.IsCastle() {
					hasLegalMove = isLegalCastle(pos, move)
				} else {
					// Board-only make: this legality probe reads nothing but the board
					// (isInCheck), so the hash/tag/clock/InCheck-tag bookkeeping of the
					// full MakeMove — paid at EVERY horizon entry — is skipped.
					pos.partialMakeMove(move)
					if !isInCheck(pos, move.MovingPiece().Color()) {
						hasLegalMove = true
					}
					pos.partialUnMakeMove(move)
				}
			}
			if !hasLegalMove {
				// Stalemate is a draw regardless of material balance.
				info.QStalemates++
				return 0
			}
		}
	}

	// Stand-pat via the exact eval cache (qsearch re-evaluates at ~every non-check
	// qnode and is ~42% of middlegame nodes). The lazy-margin fast-out this used to
	// route through (evaluateLazyStandPat) is pinned dead — qsearchLazyMargin=100000
	// means lazyFailHigh never fires — so this is value-identical; re-route through a
	// cache-aware lazy path if that margin is ever unpinned (SHELVED 2026-06-02).
	previous := EmptyMove
	if T1104CorrMore != 0 && ply > 0 {
		previous = info.MoveStack[ply-1]
	}
	standPat := info.history.correctedStandPatPrevious(pos, info.evaluator, previous)
	// A non-cutting bound can still improve the horizon estimate. A lower
	// bound supplies a floor and an upper bound supplies a ceiling; each only
	// replaces the estimate in that direction. Keep mate-distance scores out
	// of static margins. Check, draw and cancellation handling precede this.
	// The same cutoff guard applies here because stand-pat can return at beta.
	if allowTTCutoff && ttHit {
		boundScore := scoreFromTT(ttEvalRaw, ply)
		if abs(boundScore) < MATE_IN_MAX &&
			((ttNodeType == LowerBound && boundScore > standPat) ||
				(ttNodeType == UpperBound && boundScore < standPat)) {
			standPat = boundScore
		}
	}
	if standPat >= beta {
		info.QStandPatCuts++
		return failHighScore(standPat, beta)
	}

	bestScore := standPat
	bestMove := EmptyMove
	if cycleMove != EmptyMove && bestScore < 0 {
		bestScore, bestMove = 0, cycleMove
	}
	if standPat > alpha {
		alpha = standPat
	}

	// Keep the existing noisy class and its selection order. The optional
	// legal quiet checks form a separate suffix, bounded by the full move buffer.
	captureCount := GenerateCapturesIntoBuffer(pos, info.CaptureBuffer[:])
	var captures [256]Move
	copy(captures[:], (*info.CaptureBuffer)[:captureCount])
	captureCount += appendQuietPromotions(pos, captures[captureCount:])
	moveCount := captureCount
	if qchecks {
		moveCount += appendWave2QChecks(pos, captures[moveCount:], qframe.moveBuffer[:])
		info.QChecksAdmitted += uint64(moveCount - captureCount)
	}

	// MVV/LVA scores for an INCREMENTAL selection-sort (select-max per iter, stop at
	// cutoff — avoids the upfront full-sort cost the void "-129" comment cited).
	// Encoding-only (victim/attacker seeWeight, no board access); ttMove forced top.
	var capScore [96]int
	for i := 0; i < captureCount; i++ {
		capScore[i] = info.history.wave2QCaptureScore(captures[i], ttMove)
	}

	for i := 0; i < moveCount; i++ {
		// incremental selection: pull the best-scored remaining capture to i
		best := i
		for j := i + 1; j < captureCount; j++ {
			if capScore[j] > capScore[best] {
				best = j
			}
		}
		if i < captureCount {
			captures[i], captures[best] = captures[best], captures[i]
			capScore[i], capScore[best] = capScore[best], capScore[i]
		}
		move := captures[i]

		// Delta pruning: skip captures that cannot possibly raise alpha. For
		// promotion-captures, include the promotion gain so we don't prune a
		// winning Pxf8=Q that would actually deliver a queen.
		gain := int(move.CapturedPiece().seeWeight())
		if move.PromoType() != NoType {
			promoPiece := GetPiece(move.PromoType(), move.MovingPiece().Color())
			gain += int(promoPiece.seeWeight()) - 100
		}
		if i < captureCount && standPat+gain+DELTA_MARGIN <= alpha {
			info.QDeltaPrunes++
			continue
		}

		// SEE pruning: skip losing captures (skip the full swap when provably non-losing).
		if i < captureCount && !seeNonLosingByMVV(move) && staticExchangeEvaluation(pos, move) < 0 {
			info.QSEEPrunes++
			continue
		}

		evalMove := info.evaluator.mustPrepareMove(pos, move)
		ep, tag, hc, _ := pos.MakeMove(move)
		info.prefetchTT(pos)
		if isInCheck(pos, move.MovingPiece().Color()) {
			pos.UnMakeMove(move, tag, ep, hc)
			continue
		}
		if !info.startChild() {
			pos.UnMakeMove(move, tag, ep, hc)
			return stoppedSearchScore
		}
		info.evaluator.mustPushMadeMove(pos, evalMove, move, tag, ep, hc)
		if i >= captureCount {
			info.QChecksSearched++
		}

		if T1104CorrMore != 0 || QEvasionOrder != 0 {
			info.MoveStack[ply] = move
		}
		score := -searchQuiescence(pos, -beta, -alpha, ply+1, info, qDepth+1, true)
		info.evaluator.mustPop()
		pos.UnMakeMove(move, tag, ep, hc)
		if info.Stopped {
			return stoppedSearchScore
		}

		if score > bestScore {
			bestScore = score
			bestMove = move
		}
		if score >= beta {
			info.QBetaCutoffs++
			// Fail-high: store a lower bound (the cutting capture) at depth 0 (S3).
			// Only fail-highs are stored — the common non-failing-high case would
			// flood the TT with depth-0 entries and evict deeper main-search ones.
			// T19: carry the ttPv mark forward. Qsearch already probed this slot, so
			// preserving it is free — and dropping it would let a depth-0 store erase a
			// mark the main search had earned, silently weakening the LMR adjustment on
			// exactly the nodes it is meant to protect. (SF preserves ttPv likewise.)
			cutoffScore := failHighScore(score, beta)
			info.tt.Set(ttHash, bestMove, scoreToTT(cutoffScore, ply), 0, LowerBound, ttHit && ttPvEntry)
			info.QSearchTTStores++
			return cutoffScore
		}
		if score > alpha {
			alpha = score
		}
	}

	return bestScore
}

// contPlies reads only live ancestor slots; root and shallow nodes have no
// distant context. The option-off path does not inspect the stack.
func (info *SearchInfo) contPlies(ply int) (prev4, prev6 Move) {
	if T1104ContPlies != 0 {
		if ply >= 4 {
			prev4 = info.MoveStack[ply-4]
		}
		if ply >= 6 {
			prev6 = info.MoveStack[ply-6]
		}
	}
	return
}
