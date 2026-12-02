package engine

// Search v2 parameters. Every margin and coefficient of the v2 searcher lives here and is registered as a UCI spin
// named V2_<Name>, so a tuner can move all of them together. Starting values are ngn's own: v1's tuned analogue where
// one exists, otherwise a round number chosen from the table ranges it works against. None come from another engine.

// SearchV2 selects the v2 searcher (1, the default since 0.5.0) or the v1 searcher (0).
var SearchV2 = 1

var (
	// Node-entry pruning.
	v2RazorBase     = 260 // razoring: eval + base + quad*d*d < alpha, confirmed by qsearch
	v2RazorQuad     = 210
	v2RFPDepth      = 9  // reverse futility only at d <= this
	v2RFPMul        = 62 // cp per ply (v1's tuned ReverseFutilityMargin is 57)
	v2RFPImprove    = 52 // subtracted when improving
	v2RFPWorsen     = 18 // subtracted when the opponent's eval is worsening
	v2RFPCorr       = 0  // cp per 256 of |correction| added to the margin (uncertainty)
	v2NMPStatMul    = 22 // NMP needs static >= beta - mul*d + base
	v2NMPStatBase   = 170
	v2NMPBase       = 4 // R = base + d/div + min((eval-beta)/evaldiv, cap)
	v2NMPDiv        = 3
	v2NMPEvalDiv    = 190
	v2NMPEvalCap    = 3
	v2NMPVerify     = 14 // verify null-move cutoffs at d >= this
	v2NMPVerifyFrac = 11 // verification disables null moves until ply + (depth-R)*this/16
	v2PCDepth       = 5
	v2PCMargin      = 230
	v2PCImprove     = 40
	v2IIRDepth      = 4

	// Move-loop pruning.
	v2LMPBase    = 4 // late-move pruning: moveCount >= base + d*d*quad/16, times notImp/16 when not improving
	v2LMPQuad    = 16
	v2LMPNotImp  = 10
	v2FutBase    = 95 // quiet futility on lmrDepth: eval + base + mul*lmrDepth + hist/div <= alpha
	v2FutMul     = 105
	v2FutHistDiv = 256
	v2FutDepth   = 12
	v2HistPrune  = 3800 // quiet with combined history < -this*d at d <= v2HistPruneD is skipped
	v2HistPruneD = 4
	v2SEEQuiet   = 26 // quiet SEE < -this*lmrDepth^2 is skipped
	v2SEENoisy   = 88 // noisy SEE < -this*d - captHist/v2SEENoisyH is skipped
	v2SEENoisyH  = 40
	v2BNFPBase   = 100 // bad-noisy futility: eval + captured + base + mul*d <= alpha ends the loop
	v2BNFPMul    = 80
	v2BNFPDepth  = 6

	// Singular extensions.
	v2SEDepth        = 6
	v2SEMargin       = 96 // sBeta = ttScore - margin*d/64
	v2SEDouble       = 18 // double extension when score < sBeta - this (non-PV)
	v2SETriple       = 110
	v2SEMaxDbl       = 8 // cap on double+ extensions along one path
	v2AlphaRaise     = 1 // 1: after alpha is raised at 2 < d < maxD, later moves search one ply shallower
	v2AlphaRaiseMaxD = 11

	// Late-move reductions, all in 1/1024 ply.
	v2LRQuietBase  = 900 // quiet table: base + mul*ln(d)*ln(m)
	v2LRQuietMul   = 430
	v2LRNoisyBase  = 150
	v2LRNoisyMul   = 320
	v2LRCut        = 1500 // more reduction at cut nodes
	v2LRTTPv       = 1100 // less at ttPv nodes
	v2LRTTPvGood   = 400  // and this much less again when the TT score beat alpha with enough depth
	v2LRPV         = 800
	v2LRCheck      = 900 // less for moves that give check (instead of extending them)
	v2LRImprove    = 500 // more when not improving
	v2LRTTCapture  = 900 // more for quiets when the TT move is a capture
	v2LRCutoffs    = 900 // more when the child line already produced 3+ cutoffs
	v2LRHistQuiet  = 16000
	v2LRHistNoisy  = 8000
	v2LRCorr       = 0  // less per 256 of |correction| (uncertain eval reduces less)
	v2LRDeeper     = 50 // after a good LMR re-search: go one deeper when score > best + this + 2*newDepth
	v2LRNoTTCutRed = 1  // zero-window full-depth searches at cut nodes without a TT move drop one ply

	// Histories (int16 tables, gravity updates).
	v2HistBonusMul = 170
	v2HistBonusSub = 40
	v2HistBonusMax = 1800
	v2HistMalusMul = 200
	v2HistMalusSub = 40
	v2HistMalusMax = 1500
	v2HistBoostCP  = 100 // a cutoff beyond beta + this counts one ply deeper
	v2EvalHistMul  = 6   // eval-delta history: bonus = clamp(-(eval+prevEval)*mul, -max, max)
	v2EvalHistMax  = 1200
	v2CaptValueMul = 7 // noisy order: mul*captured value + captHist
	v2GoodNoisyDiv = 24
	v2ContWeight4  = 512 // ply-4 continuation history weight, /1024

	// Correction history.
	v2CorrPawn   = 96 // table weights, /1024 (11/30 7:55 PM: /64 units at 4.75x total were ~20x too strong)
	v2CorrNPW    = 64
	v2CorrNPB    = 64
	v2CorrMinor  = 48
	v2CorrMajor  = 48
	v2CorrCont1  = 32
	v2CorrCont2  = 32
	v2CorrMaxCP  = 220 // clamp on the total correction, cp
	v2CorrUpdDiv = 64  // update step = clamp(diff*16*d/div); 11/30 9:08 PM: div 64 +225 vs v1 at 20k (8: broken, 32: +177, 128: +213)

	// Quiescence.
	v2QFutility = 150
	v2QSEE      = -30

	// Root.
	v2AspBase     = 12
	v2AspAvgDiv   = 15000
	v2AspWiden    = 50 // percent added to delta after each fail
	v2FailMedium  = 1  // 1: non-PV beta cutoffs return (best*d*16 + beta*w) / (d*16 + w)
	v2FailMediumW = 24

	// Hindsight depth adjustment (off until measured).
	v2Hindsight       = 0
	v2HindsightMargin = 170
)

func init() {
	params := []TunableParam{
		{"SearchV2", &SearchV2, 1, 0, 1},
		{"V2_RazorBase", &v2RazorBase, 260, 0, 1000},
		{"V2_RazorQuad", &v2RazorQuad, 210, 0, 1000},
		{"V2_RFPDepth", &v2RFPDepth, 9, 0, 16},
		{"V2_RFPMul", &v2RFPMul, 62, 10, 200},
		{"V2_RFPImprove", &v2RFPImprove, 52, 0, 200},
		{"V2_RFPWorsen", &v2RFPWorsen, 18, 0, 100},
		{"V2_RFPCorr", &v2RFPCorr, 0, 0, 256},
		{"V2_NMPStatMul", &v2NMPStatMul, 22, 0, 100},
		{"V2_NMPStatBase", &v2NMPStatBase, 170, 0, 600},
		{"V2_NMPBase", &v2NMPBase, 4, 1, 8},
		{"V2_NMPDiv", &v2NMPDiv, 3, 1, 8},
		{"V2_NMPEvalDiv", &v2NMPEvalDiv, 190, 50, 600},
		{"V2_NMPEvalCap", &v2NMPEvalCap, 3, 0, 8},
		{"V2_NMPVerify", &v2NMPVerify, 14, 6, 40},
		{"V2_NMPVerifyFrac", &v2NMPVerifyFrac, 11, 4, 16},
		{"V2_PCDepth", &v2PCDepth, 5, 3, 12},
		{"V2_PCMargin", &v2PCMargin, 230, 50, 500},
		{"V2_PCImprove", &v2PCImprove, 40, 0, 200},
		{"V2_IIRDepth", &v2IIRDepth, 4, 2, 10},
		{"V2_LMPBase", &v2LMPBase, 4, 0, 40},
		{"V2_LMPQuad", &v2LMPQuad, 16, 4, 64},
		{"V2_LMPNotImp", &v2LMPNotImp, 10, 0, 32},
		{"V2_FutBase", &v2FutBase, 95, 0, 400},
		{"V2_FutMul", &v2FutMul, 105, 20, 300},
		{"V2_FutHistDiv", &v2FutHistDiv, 256, 16, 1024},
		{"V2_FutDepth", &v2FutDepth, 12, 1, 20},
		{"V2_HistPrune", &v2HistPrune, 3800, 0, 20000},
		{"V2_HistPruneD", &v2HistPruneD, 4, 0, 10},
		{"V2_SEEQuiet", &v2SEEQuiet, 26, 0, 200},
		{"V2_SEENoisy", &v2SEENoisy, 88, 0, 300},
		{"V2_SEENoisyH", &v2SEENoisyH, 40, 8, 256},
		{"V2_BNFPBase", &v2BNFPBase, 100, 0, 500},
		{"V2_BNFPMul", &v2BNFPMul, 80, 0, 300},
		{"V2_BNFPDepth", &v2BNFPDepth, 6, 0, 16},
		{"V2_SEDepth", &v2SEDepth, 6, 4, 12},
		{"V2_SEMargin", &v2SEMargin, 96, 16, 400},
		{"V2_SEDouble", &v2SEDouble, 18, 0, 200},
		{"V2_SETriple", &v2SETriple, 110, 0, 400},
		{"V2_SEMaxDbl", &v2SEMaxDbl, 8, 0, 32},
		{"V2_AlphaRaise", &v2AlphaRaise, 1, 0, 1},
		{"V2_AlphaRaiseMaxD", &v2AlphaRaiseMaxD, 11, 3, 40},
		{"V2_LRQuietBase", &v2LRQuietBase, 900, -1024, 3072},
		{"V2_LRQuietMul", &v2LRQuietMul, 430, 100, 1024},
		{"V2_LRNoisyBase", &v2LRNoisyBase, 150, -1024, 3072},
		{"V2_LRNoisyMul", &v2LRNoisyMul, 320, 50, 1024},
		{"V2_LRCut", &v2LRCut, 1500, 0, 4096},
		{"V2_LRTTPv", &v2LRTTPv, 1100, 0, 4096},
		{"V2_LRTTPvGood", &v2LRTTPvGood, 400, 0, 2048},
		{"V2_LRPV", &v2LRPV, 800, 0, 4096},
		{"V2_LRCheck", &v2LRCheck, 900, 0, 4096},
		{"V2_LRImprove", &v2LRImprove, 500, 0, 2048},
		{"V2_LRTTCapture", &v2LRTTCapture, 900, 0, 4096},
		{"V2_LRCutoffs", &v2LRCutoffs, 900, 0, 4096},
		{"V2_LRHistQuiet", &v2LRHistQuiet, 16000, 2000, 64000},
		{"V2_LRHistNoisy", &v2LRHistNoisy, 8000, 1000, 64000},
		{"V2_LRCorr", &v2LRCorr, 0, 0, 1024},
		{"V2_LRDeeper", &v2LRDeeper, 50, 0, 200},
		{"V2_LRNoTTCutRed", &v2LRNoTTCutRed, 1, 0, 1},
		{"V2_HistBonusMul", &v2HistBonusMul, 170, 20, 600},
		{"V2_HistBonusSub", &v2HistBonusSub, 40, 0, 400},
		{"V2_HistBonusMax", &v2HistBonusMax, 1800, 200, 4000},
		{"V2_HistMalusMul", &v2HistMalusMul, 200, 20, 600},
		{"V2_HistMalusSub", &v2HistMalusSub, 40, 0, 400},
		{"V2_HistMalusMax", &v2HistMalusMax, 1500, 200, 4000},
		{"V2_HistBoostCP", &v2HistBoostCP, 100, 0, 500},
		{"V2_EvalHistMul", &v2EvalHistMul, 6, 0, 40},
		{"V2_EvalHistMax", &v2EvalHistMax, 1200, 0, 4000},
		{"V2_CaptValueMul", &v2CaptValueMul, 7, 1, 32},
		{"V2_GoodNoisyDiv", &v2GoodNoisyDiv, 24, 4, 128},
		{"V2_ContWeight4", &v2ContWeight4, 512, 0, 1024},
		{"V2_CorrPawn", &v2CorrPawn, 96, 0, 1024},
		{"V2_CorrNPW", &v2CorrNPW, 64, 0, 1024},
		{"V2_CorrNPB", &v2CorrNPB, 64, 0, 1024},
		{"V2_CorrMinor", &v2CorrMinor, 48, 0, 1024},
		{"V2_CorrMajor", &v2CorrMajor, 48, 0, 1024},
		{"V2_CorrCont1", &v2CorrCont1, 32, 0, 1024},
		{"V2_CorrCont2", &v2CorrCont2, 32, 0, 1024},
		{"V2_CorrMaxCP", &v2CorrMaxCP, 220, 0, 600},
		{"V2_CorrUpdDiv", &v2CorrUpdDiv, 64, 1, 512},
		{"V2_QFutility", &v2QFutility, 150, 0, 500},
		{"V2_QSEE", &v2QSEE, -30, -300, 100},
		{"V2_AspBase", &v2AspBase, 12, 4, 60},
		{"V2_AspAvgDiv", &v2AspAvgDiv, 15000, 2000, 100000},
		{"V2_AspWiden", &v2AspWiden, 50, 10, 200},
		{"V2_FailMedium", &v2FailMedium, 1, 0, 1},
		{"V2_FailMediumW", &v2FailMediumW, 24, 0, 64},
		{"V2_Hindsight", &v2Hindsight, 0, 0, 1},
		{"V2_HindsightMargin", &v2HindsightMargin, 170, 0, 600},
	}
	TunableSearchParams = append(TunableSearchParams, params...)
}
