package engine

import "math/bits"

// Search v2: a from-scratch principal-variation searcher selected by the SearchV2 option. It reuses ngn's board,
// move generation, evaluator stack, transposition table, node accounting and time manager, and owns its own
// histories, correction history, move picker and per-ply stack.
// Ideas come from published engines and the literature; the code and every constant are ngn's own.

const (
	v2MaxPly  = 120
	v2Off     = 6 // frames[ply+v2Off]; frames below v2Off are pre-root sentinels
	v2Inf     = 31000
	v2NoEval  = -31500
	v2Pickers = 2*v2MaxPly + 32
)

type v2Stage uint8

const (
	v2StageTT v2Stage = iota
	v2StageGenNoisy
	v2StageGoodNoisy
	v2StageGenQuiet
	v2StageQuiet
	v2StageBadNoisy
	v2StageDone
)

// v2Frame is the state that belongs to one ply of the current line.
type v2Frame struct {
	move        Move         // the move that led to this ply (EmptyMove at the root and after a null move)
	cont        *v2ContTable // continuation table of that move, nil if none
	mainHist    *int16       // main-history entry of that move if it was quiet, else nil
	staticEval  int          // corrected static eval, v2NoEval in check
	corr        int          // the correction applied, cp
	excluded    Move         // singular-verification exclusion
	inCheck     bool
	ttPv        bool
	isNull      bool
	cutoffs     int // beta cutoffs by nodes at this ply since the parent's node started
	doubleExt   int
	killerStore Move
	priorRed    int // LMR reduction (1/1024 ply) the parent applied to the move that led here, 0 if none
}

// v2Picker is one node invocation's move list. Every invocation (including same-ply re-entries such as singular
// verification) takes its own slot from a pool, so no re-entry can clobber an outer move loop.
type v2Picker struct {
	stage      v2Stage
	ttMove     Move
	ttYielded  bool
	killer     Move
	counter    Move
	threats    uint64 // squares the opponent attacks
	pawnThreat uint64 // ... with pawns
	minorThr   uint64 // ... with minors or pawns
	rookThr    uint64 // ... with rooks, minors or pawns
	haveThreat bool
	n, idx     int
	nBad, iBad int
	nQuiets    int
	nNoisy     int
	moves      [256]Move
	scores     [256]int32
	hscore     [256]int32 // history-only part of a quiet's score (pruning and LMR)
	bad        [64]Move
	quiets     [64]Move
	noisy      [32]Move
}

type v2State struct {
	hist      v2History
	corr      v2Corr
	frames    [v2MaxPly + v2Off + 4]v2Frame
	pickers   [v2Pickers]v2Picker
	top       int
	nmpMinPly int
	rootBest  Move
	rootNodes uint64 // nodes spent under the current best root move
	lastPoll  uint64
	ttRule50  bool
	evalCache [1 << v2EvalCacheBits]v2EvalEntry
}

const v2EvalCacheBits = 18

// v2EvalEntry caches one raw static eval by the position's TT key (which includes the halfmove clock when the TT
// is clock-scoped), so re-visits skip the evaluator. It holds no search decision, only time per node.
type v2EvalEntry struct {
	key  uint64
	eval int32
}

func (s *v2State) rawEval(pos *Position, info *SearchInfo, key uint64) int {
	e := &s.evalCache[key&(1<<v2EvalCacheBits-1)]
	if e.key == key {
		return int(e.eval)
	}
	v := info.evaluator.searchStaticEval(pos)
	e.key, e.eval = key, int32(v)
	return v
}

func (h *workerHistory) v2state() *v2State {
	if h.v2 == nil {
		h.v2 = new(v2State)
	}
	return h.v2
}

func (s *v2State) clear() {
	s.hist.clear()
	s.corr.clear()
	clear(s.evalCache[:])
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func v2Abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func v2Lsb(x uint64) int { return bits.TrailingZeros64(x) }

func v2Quiet(m Move) bool { return !m.IsCapture() && m.PromoType() == NoType }

func v2HasNonPawn(b *Bitboard, c Color) bool {
	p := &b.pieces
	if c == White {
		return p[WhiteKnight]|p[WhiteBishop]|p[WhiteRook]|p[WhiteQueen] != 0
	}
	return p[BlackKnight]|p[BlackBishop]|p[BlackRook]|p[BlackQueen] != 0
}

func (s *v2State) key(hash uint64, hmc uint8) uint64 {
	if s.ttRule50 {
		hash ^= (uint64(hmc) + 1) * 0x9e3779b97f4a7c15
	}
	return hash
}

// poll checks the external stop and the clock. With NodeCountOnce it runs every 1,024 nodes (checkSearchTime then reads
// the clock each call). With legacy accounting the time manager itself reads the clock only every 1,024th call, so poll
// must call it at every node, or the clock would be read about once per million nodes.
func (s *v2State) poll(info *SearchInfo) bool {
	if NodeCountOnce != 0 {
		if info.Nodes-s.lastPoll < 1024 {
			return info.Stopped
		}
		s.lastPoll = info.Nodes
	}
	if info.shouldStopForControl(NodeCountOnce == 0) || (info.RootDepth > 1 && info.checkSearchTime(info.RootDepth, timeCheckActiveSearch)) {
		info.Stopped = true
	}
	return info.Stopped
}

func (s *v2State) fr(ply int) *v2Frame { return &s.frames[ply+v2Off] }

// contAt returns the continuation table of the move k plies back from a node at ply (k=1: the move that led here).
func (s *v2State) contAt(ply, k int) *v2ContTable { return s.frames[ply+v2Off-k+1].cont }

func (s *v2State) pawnBucket(pos *Position) int {
	return v2PawnBucket(v2Mix(pos.Board.pieces[WhitePawn], pos.Board.pieces[BlackPawn]))
}

// ---------------------------------------------------------------------------------------------------------------
// Threats and history scoring.

func v2PawnAttacks(pawns uint64, c Color) uint64 {
	const notA = 0xfefefefefefefefe
	const notH = 0x7f7f7f7f7f7f7f7f
	if c == White {
		return (pawns<<7)&notH | (pawns<<9)&notA
	}
	return (pawns>>7)&notA | (pawns>>9)&notH
}

func (s *v2State) ensureThreats(p *v2Picker, pos *Position) {
	if p.haveThreat {
		return
	}
	p.haveThreat = true
	b := &pos.Board
	them := pos.Turn().Other()
	occ := b.occupiedByColor[0] | b.occupiedByColor[1]
	var pn, kn, bi, rk, qn, kg Piece
	if them == White {
		pn, kn, bi, rk, qn, kg = WhitePawn, WhiteKnight, WhiteBishop, WhiteRook, WhiteQueen, WhiteKing
	} else {
		pn, kn, bi, rk, qn, kg = BlackPawn, BlackKnight, BlackBishop, BlackRook, BlackQueen, BlackKing
	}
	pawnT := v2PawnAttacks(b.pieces[pn], them)
	minorT := pawnT
	for x := b.pieces[kn]; x != 0; x &= x - 1 {
		minorT |= KnightAttacks[v2Lsb(x)]
	}
	for x := b.pieces[bi]; x != 0; x &= x - 1 {
		minorT |= GetBishopAttacks(v2Lsb(x), occ)
	}
	rookT := minorT
	for x := b.pieces[rk]; x != 0; x &= x - 1 {
		rookT |= GetRookAttacks(v2Lsb(x), occ)
	}
	all := rookT
	for x := b.pieces[qn]; x != 0; x &= x - 1 {
		all |= GetQueenAttacks(v2Lsb(x), occ)
	}
	for x := b.pieces[kg]; x != 0; x &= x - 1 {
		all |= KingAttacks[v2Lsb(x)]
	}
	p.pawnThreat, p.minorThr, p.rookThr, p.threats = pawnT, minorT, rookT, all
}

// mainEntry needs the threats computed.
func (s *v2State) mainEntry(p *v2Picker, stm Color, m Move) *int16 {
	from, to := m.Source(), m.Destination()
	t := 0
	if p.threats&(1<<uint(from)) != 0 {
		t = 1
	}
	if p.threats&(1<<uint(to)) != 0 {
		t |= 2
	}
	return &s.hist.main[stm][from][to][t]
}

// quietHistory is the history score used for ordering, pruning and LMR (threats must be computed).
func (s *v2State) quietHistory(p *v2Picker, pos *Position, ply int, m Move) int {
	stm := pos.Turn()
	pc, to := m.MovingPiece(), m.Destination()
	h := int(*s.mainEntry(p, stm, m))
	if c := s.contAt(ply, 1); c != nil {
		h += int(c[pc][to])
	}
	if c := s.contAt(ply, 2); c != nil {
		h += int(c[pc][to])
	}
	if c := s.contAt(ply, 4); c != nil {
		h += int(c[pc][to]) * v2ContWeight4 / 1024
	}
	h += int(s.hist.pawn[s.pawnBucket(pos)][pc][to]) / 2
	return h
}

func v2CapturedType(m Move) int {
	cp := m.CapturedPiece()
	if cp == NoPiece {
		return 0
	}
	return int(cp.Type())
}

func (s *v2State) captHist(m Move) int {
	return int(s.hist.capture[m.MovingPiece()][m.Destination()][v2CapturedType(m)])
}

// ---------------------------------------------------------------------------------------------------------------
// Staged move picker.

func (s *v2State) pickerInit(p *v2Picker, f *v2Frame, ttMove Move) {
	p.stage = v2StageTT
	p.ttMove = ttMove
	p.ttYielded = false
	p.haveThreat = false
	p.n, p.idx, p.nBad, p.iBad = 0, 0, 0, 0
	p.nQuiets, p.nNoisy = 0, 0
	p.killer = f.killerStore
	p.counter = EmptyMove
	if prev := f.move; prev != EmptyMove {
		p.counter = s.hist.counter[prev.MovingPiece()][prev.Destination()]
	}
}

func (s *v2State) next(p *v2Picker, pos *Position, ply int, skipQuiets bool) Move {
	for {
		switch p.stage {
		case v2StageTT:
			p.stage = v2StageGenNoisy
			if p.ttMove != EmptyMove && moveIsPseudoLegal(pos, p.ttMove) {
				p.ttYielded = true
				return p.ttMove
			}
		case v2StageGenNoisy:
			n := GenerateCapturesIntoBuffer(pos, p.moves[:])
			n += appendQuietPromotions(pos, p.moves[n:])
			k := 0
			for i := 0; i < n; i++ {
				m := p.moves[i]
				if p.ttYielded && m == p.ttMove {
					continue
				}
				sc := v2CaptValueMul*v2PieceValue[v2CapturedType(m)] + s.captHist(m)
				if pt := m.PromoType(); pt != NoType {
					if pt == Queen {
						sc += v2CaptValueMul * 900
					} else {
						sc -= 100000
					}
				}
				p.moves[k], p.scores[k] = m, int32(sc)
				k++
			}
			p.n, p.idx = k, 0
			p.stage = v2StageGoodNoisy
		case v2StageGoodNoisy:
			for p.idx < p.n {
				best := p.idx
				for j := p.idx + 1; j < p.n; j++ {
					if p.scores[j] > p.scores[best] {
						best = j
					}
				}
				p.moves[p.idx], p.moves[best] = p.moves[best], p.moves[p.idx]
				p.scores[p.idx], p.scores[best] = p.scores[best], p.scores[p.idx]
				m, sc := p.moves[p.idx], int(p.scores[p.idx])
				p.idx++
				if pt := m.PromoType(); pt == NoType || pt == Queen {
					if seeNonLosingByMVV(m) || staticExchangeEvaluation(pos, m) >= -sc/v2GoodNoisyDiv {
						return m
					}
				}
				if p.nBad < len(p.bad) {
					p.bad[p.nBad] = m
					p.nBad++
				}
			}
			p.stage = v2StageGenQuiet
		case v2StageGenQuiet:
			if skipQuiets {
				p.stage = v2StageBadNoisy
				continue
			}
			s.ensureThreats(p, pos)
			n := GenerateMovesIntoBuffer(pos, p.moves[:])
			k := 0
			for i := 0; i < n; i++ {
				m := p.moves[i]
				if !v2Quiet(m) || (p.ttYielded && m == p.ttMove) {
					continue
				}
				h := s.quietHistory(p, pos, ply, m)
				sc := h
				from, to := uint64(1)<<uint(m.Source()), uint64(1)<<uint(m.Destination())
				switch m.MovingPiece().Type() {
				case Queen:
					if p.rookThr&from != 0 {
						sc += 14000
					}
					if p.rookThr&to != 0 {
						sc -= 14000
					}
				case Rook:
					if p.minorThr&from != 0 {
						sc += 9000
					}
					if p.minorThr&to != 0 {
						sc -= 9000
					}
				case Knight, Bishop:
					if p.pawnThreat&from != 0 {
						sc += 7000
					}
					if p.pawnThreat&to != 0 {
						sc -= 7000
					}
				}
				if m == p.killer {
					sc += 1 << 20
				} else if m == p.counter {
					sc += 1 << 19
				}
				p.moves[k], p.scores[k], p.hscore[k] = m, int32(sc), int32(h)
				k++
			}
			p.n, p.idx = k, 0
			p.stage = v2StageQuiet
		case v2StageQuiet:
			if !skipQuiets && p.idx < p.n {
				best := p.idx
				for j := p.idx + 1; j < p.n; j++ {
					if p.scores[j] > p.scores[best] {
						best = j
					}
				}
				p.moves[p.idx], p.moves[best] = p.moves[best], p.moves[p.idx]
				p.scores[p.idx], p.scores[best] = p.scores[best], p.scores[p.idx]
				p.hscore[p.idx], p.hscore[best] = p.hscore[best], p.hscore[p.idx]
				m := p.moves[p.idx]
				p.idx++
				return m
			}
			p.stage = v2StageBadNoisy
		case v2StageBadNoisy:
			if p.iBad < p.nBad {
				m := p.bad[p.iBad]
				p.iBad++
				return m
			}
			p.stage = v2StageDone
		default:
			return EmptyMove
		}
	}
}

// ---------------------------------------------------------------------------------------------------------------
// History updates.

func (s *v2State) updateQuiet(p *v2Picker, pos *Position, ply int, m Move, bonus int) {
	stm := pos.Turn()
	pc, to := m.MovingPiece(), m.Destination()
	s.ensureThreats(p, pos)
	v2Gravity(s.mainEntry(p, stm, m), bonus)
	if c := s.contAt(ply, 1); c != nil {
		v2Gravity(&c[pc][to], bonus)
	}
	if c := s.contAt(ply, 2); c != nil {
		v2Gravity(&c[pc][to], bonus)
	}
	if c := s.contAt(ply, 4); c != nil {
		v2Gravity(&c[pc][to], bonus*v2ContWeight4/1024)
	}
	v2Gravity(&s.hist.pawn[s.pawnBucket(pos)][pc][to], bonus)
}

func (s *v2State) updateCont(ply int, m Move, bonus int) {
	pc, to := m.MovingPiece(), m.Destination()
	if c := s.contAt(ply, 1); c != nil {
		v2Gravity(&c[pc][to], bonus)
	}
	if c := s.contAt(ply, 2); c != nil {
		v2Gravity(&c[pc][to], bonus)
	}
}

func (s *v2State) updateCapture(m Move, bonus int) {
	v2Gravity(&s.hist.capture[m.MovingPiece()][m.Destination()][v2CapturedType(m)], bonus)
}

// ---------------------------------------------------------------------------------------------------------------
// Main search.

func v2ClampEval(v int) int {
	return max(-MATE_IN_MAX+1, min(MATE_IN_MAX-1, v))
}

func (s *v2State) search(pos *Position, info *SearchInfo, depth, ply, alpha, beta int, cutNode bool) int {
	if depth <= 0 {
		return s.qsearch(pos, info, ply, alpha, beta)
	}
	if info.Stopped || s.poll(info) {
		return 0
	}
	root := ply == 0
	if ply > info.SelDepth {
		info.SelDepth = ply
	}
	hash := pos.Hash()
	if !root {
		if score, draw := searchDrawScore(pos, ply, hash, info); draw {
			return score
		}
		if ply >= v2MaxPly || s.top >= v2Pickers {
			if pos.IsInCheck() {
				return 0
			}
			return v2ClampEval(info.evaluator.searchStaticEval(pos))
		}
		alpha = max(alpha, -MATE_VALUE+ply)
		beta = min(beta, MATE_VALUE-ply-1)
		if alpha >= beta {
			return alpha
		}
	}
	savedRep := info.RepStackLen
	if savedRep < len(info.RepStack) {
		info.RepStack[savedRep] = hash
		info.RepStackLen = savedRep + 1
	}
	p := &s.pickers[s.top]
	s.top++
	score := s.node(pos, info, s.fr(ply), p, hash, depth, ply, alpha, beta, root, cutNode, savedRep)
	s.top--
	info.RepStackLen = savedRep
	return score
}

func (s *v2State) node(pos *Position, info *SearchInfo, f *v2Frame, p *v2Picker, hash uint64, depth, ply, alpha, beta int, root, cutNode bool, savedRep int) int {
	pvNode := beta-alpha > 1
	stm := pos.Turn()
	inCheck := pos.IsInCheck()
	f.inCheck = inCheck
	excluded := f.excluded
	key := s.key(hash, pos.HalfMoveClock)

	ttMove, ttScore, ttDepth, ttBound, ttHit := EmptyMove, 0, 0, NodeType(0), false
	if excluded == EmptyMove {
		m, sc, d, b, hit, pv := info.tt.Get(key)
		if hit {
			ttMove, ttScore, ttDepth, ttBound, ttHit = m, scoreFromTT(sc, ply), int(d), b, true
		}
		f.ttPv = pvNode || (hit && pv)
	}
	ttCapture := ttMove != EmptyMove && !v2Quiet(ttMove)

	// Transposition cutoff.
	if !pvNode && ttHit && ttDepth >= depth && pos.HalfMoveClock < 90 &&
		(ttBound == Exact || (ttBound == LowerBound && ttScore >= beta) || (ttBound == UpperBound && ttScore <= alpha)) {
		if ttMove != EmptyMove && ttScore >= beta && v2Quiet(ttMove) && moveIsPseudoLegal(pos, ttMove) {
			p.haveThreat = false
			s.updateQuiet(p, pos, ply, ttMove, v2HistBonus(depth))
		}
		return ttScore
	}

	// Static evaluation.
	prev := s.fr(ply - 1)
	var keys v2CorrKeys
	eval := v2NoEval
	improving, opponentWorsening := false, false
	if inCheck {
		f.staticEval = v2NoEval
	} else if excluded != EmptyMove {
		eval = f.staticEval
	} else {
		keys = v2CorrKeysOf(&pos.Board)
		raw := s.rawEval(pos, info, key)
		f.corr = s.corr.value(stm, &keys, f.move, prev.move)
		f.staticEval = v2ClampEval(raw + f.corr)
		eval = f.staticEval
		if ttHit && v2Abs(ttScore) < MATE_IN_MAX &&
			(ttBound == Exact || (ttBound == LowerBound && ttScore > eval) || (ttBound == UpperBound && ttScore < eval)) {
			eval = ttScore
		}
	}
	if !inCheck {
		if e2 := s.fr(ply - 2).staticEval; e2 != v2NoEval {
			improving = f.staticEval > e2
		} else if e4 := s.fr(ply - 4).staticEval; e4 != v2NoEval {
			improving = f.staticEval > e4
		} else {
			improving = true
		}
		if prev.staticEval != v2NoEval {
			opponentWorsening = f.staticEval > -prev.staticEval
		}
		// Eval-delta history: the opponent's quiet move that worsened our eval relative to theirs was a good move.
		if excluded == EmptyMove && !root && prev.staticEval != v2NoEval && f.mainHist != nil && !prev.inCheck {
			b := max(-v2EvalHistMax, min(v2EvalHistMax, -(f.staticEval+prev.staticEval)*v2EvalHistMul))
			v2Gravity(f.mainHist, b)
		}
	}
	child := s.fr(ply + 1)
	child.cutoffs = 0
	child.excluded = EmptyMove
	child.priorRed = 0

	// Hindsight: a heavily reduced node whose opponent is not worsening gets a ply back; a reduced node whose
	// position turned out calmer than the parent expected gives one up.
	if v2Hindsight != 0 && !inCheck && !root && excluded == EmptyMove && prev.staticEval != v2NoEval {
		if f.priorRed >= 3*1024 && !opponentWorsening {
			depth++
		}
		if f.priorRed >= 2*1024 && depth >= 2 && f.staticEval+prev.staticEval > v2HindsightMargin {
			depth--
		}
	}

	if !pvNode && !inCheck && excluded == EmptyMove {
		// Razoring.
		if depth <= 3 && eval+v2RazorBase+v2RazorQuad*depth*depth < alpha {
			info.RepStackLen = savedRep
			v := s.qsearch(pos, info, ply, alpha, alpha+1)
			info.RepStackLen = savedRep + 1
			if info.Stopped {
				return 0
			}
			if v < alpha && v2Abs(v) < MATE_IN_MAX {
				return v
			}
		}
		// Reverse futility.
		if !f.ttPv && depth <= v2RFPDepth && v2Abs(eval) < MATE_IN_MAX && (ttMove == EmptyMove || ttCapture) {
			margin := max(0, v2RFPMul*depth-v2RFPImprove*b2i(improving)-v2RFPWorsen*b2i(opponentWorsening)) + v2RFPCorr*v2Abs(f.corr)/256
			if eval >= beta && eval-margin >= beta {
				return (eval + beta) / 2
			}
		}
		// Null move.
		if cutNode && !f.isNull && eval >= beta && f.staticEval >= beta-v2NMPStatMul*depth+v2NMPStatBase &&
			ply >= s.nmpMinPly && v2Abs(beta) < MATE_IN_MAX && v2HasNonPawn(&pos.Board, stm) {
			r := v2NMPBase + depth/v2NMPDiv + min((eval-beta)/v2NMPEvalDiv, v2NMPEvalCap)
			if !info.startChild() {
				info.Stopped = true
				return 0
			}
			en := info.evaluator.mustPrepareNull(pos)
			oldEP := pos.MakeNullMove()
			info.evaluator.mustPushMadeNull(pos, en, oldEP)
			child.move, child.cont, child.mainHist, child.isNull, child.doubleExt = EmptyMove, nil, nil, true, f.doubleExt
			v := -s.search(pos, info, depth-r, ply+1, -beta, -beta+1, false)
			info.evaluator.mustPop()
			pos.UnMakeNullMove(oldEP)
			child.isNull = false
			if info.Stopped {
				return 0
			}
			if v >= beta && v < MATE_IN_MAX {
				if s.nmpMinPly != 0 || depth < v2NMPVerify {
					return v
				}
				s.nmpMinPly = ply + (depth-r)*v2NMPVerifyFrac/16
				info.RepStackLen = savedRep
				w := s.search(pos, info, depth-r, ply, beta-1, beta, false)
				info.RepStackLen = savedRep + 1
				s.nmpMinPly = 0
				if info.Stopped {
					return 0
				}
				if w >= beta {
					return v
				}
			}
		}
		// ProbCut.
		pcBeta := beta + v2PCMargin - v2PCImprove*b2i(improving)
		if depth >= v2PCDepth && v2Abs(beta) < MATE_IN_MAX && !(ttHit && ttDepth >= depth-3 && ttScore < pcBeta) {
			v, ok := s.probCut(pos, info, f, p, key, depth, ply, pcBeta, cutNode)
			if ok {
				return v
			}
			if info.Stopped {
				return 0
			}
		}
	}

	// Internal iterative reduction.
	if (pvNode || cutNode) && depth >= v2IIRDepth && excluded == EmptyMove && (ttMove == EmptyMove || ttDepth+4 < depth) {
		depth--
	}
	origDepth := depth

	s.pickerInit(p, f, ttMove)
	alphaOrig := alpha
	bestScore, bestMove := -v2Inf, EmptyMove
	moveCount := 0
	skipQuiets := false
	nonPawn := v2HasNonPawn(&pos.Board, stm)
	for {
		move := s.next(p, pos, ply, skipQuiets)
		if move == EmptyMove {
			break
		}
		if move == excluded {
			continue
		}
		if move.IsCastle() && !isLegalCastle(pos, move) {
			continue
		}
		quiet := v2Quiet(move)
		hist := 0
		if quiet {
			if p.stage == v2StageQuiet {
				hist = int(p.hscore[p.idx-1])
			} else {
				s.ensureThreats(p, pos)
				hist = s.quietHistory(p, pos, ply, move)
			}
		} else {
			hist = s.captHist(move)
		}
		dm := min(depth, 63)
		lmrDepth := max(0, depth-1-int(v2LMR[0][dm][min(moveCount+1, 63)])/1024)

		// Move-loop pruning.
		if !root && bestScore > -MATE_IN_MAX && nonPawn {
			lmpLimit := v2LMPBase + depth*depth*v2LMPQuad/16
			if !improving {
				lmpLimit = lmpLimit * v2LMPNotImp / 16
			}
			if moveCount >= lmpLimit {
				skipQuiets = true
			}
			if quiet {
				if move != p.ttMove && !wave2GivesCheck(&pos.Board, move) {
					if skipQuiets {
						continue
					}
					// Futility: the first futile quiet ends the quiet stage. Skipping only that move and searching the
					// later quiets measured about 50 Elo worse at 20k nodes (11/30 bisect).
					if !inCheck && lmrDepth <= v2FutDepth && eval+max(0, v2FutBase+v2FutMul*lmrDepth+hist/v2FutHistDiv) <= alpha {
						skipQuiets = true
						continue
					}
				}
				if depth <= v2HistPruneD && hist < -v2HistPrune*depth {
					continue
				}
				if staticExchangeEvaluation(pos, move) < -v2SEEQuiet*lmrDepth*lmrDepth {
					continue
				}
			} else {
				// Bad-noisy futility: the first futile losing capture ends the move loop. Skipping one capture at a
				// time and guarding promotions and checks measured worse at 20k nodes (11/30 bisect).
				if (p.stage == v2StageDone || p.stage == v2StageBadNoisy) && !inCheck && depth <= v2BNFPDepth &&
					eval+v2PieceValue[v2CapturedType(move)]+v2BNFPBase+v2BNFPMul*depth <= alpha {
					break
				}
				if !seeNonLosingByMVV(move) && staticExchangeEvaluation(pos, move) < -v2SEENoisy*depth-hist/v2SEENoisyH {
					continue
				}
			}
		}

		// Singular extension.
		ext := 0
		if !root && depth >= v2SEDepth && move == ttMove && excluded == EmptyMove && (ttBound == LowerBound || ttBound == Exact) &&
			ttDepth >= depth-3 && v2Abs(ttScore) < MATE_IN_MAX && ply < 2*info.RootDepth {
			sBeta := ttScore - v2SEMargin*depth/64
			f.excluded = move
			info.RepStackLen = savedRep
			v := s.search(pos, info, (depth-1)/2, ply, sBeta-1, sBeta, cutNode)
			info.RepStackLen = savedRep + 1
			f.excluded = EmptyMove
			if info.Stopped {
				return 0
			}
			if v < sBeta {
				ext = 1
				if !pvNode && v < sBeta-v2SEDouble && f.doubleExt < v2SEMaxDbl {
					ext = 2
					if quiet && v < sBeta-v2SETriple {
						ext = 3
					}
				}
			} else if sBeta >= beta {
				return sBeta
			} else if ttScore >= beta || cutNode {
				ext = -2
			} else if ttScore <= alpha {
				ext = -1
			}
		}

		// Make the move.
		em := info.evaluator.mustPrepareMove(pos, move)
		ep, tag, hc, _ := pos.MakeMove(move)
		info.tt.prefetch(s.key(pos.Hash(), pos.HalfMoveClock))
		if isInCheck(pos, move.MovingPiece().Color()) {
			pos.UnMakeMove(move, tag, ep, hc)
			continue
		}
		if !info.startChild() {
			pos.UnMakeMove(move, tag, ep, hc)
			info.Stopped = true
			return 0
		}
		info.evaluator.mustPushMadeMove(pos, em, move, tag, ep, hc)
		moveCount++
		givesCheck := pos.IsInCheck()
		child.move, child.cont, child.isNull = move, &s.hist.cont[move.MovingPiece()][move.Destination()], false
		child.mainHist = nil
		if quiet {
			if p.haveThreat { // threats were computed before the move was made
				child.mainHist = s.mainEntry(p, stm, move)
			} else {
				child.mainHist = &s.hist.main[stm][move.Source()][move.Destination()][0]
			}
			if p.nQuiets < len(p.quiets) {
				p.quiets[p.nQuiets] = move
				p.nQuiets++
			}
		} else if p.nNoisy < len(p.noisy) {
			p.noisy[p.nNoisy] = move
			p.nNoisy++
		}
		child.doubleExt = f.doubleExt + b2i(ext >= 2)
		nodesBefore := info.Nodes
		newDepth := depth - 1 + ext

		score := 0
		if depth >= 2 && moveCount > 1+b2i(root) {
			r := int(v2LMR[b2i(!quiet)][dm][min(moveCount, 63)])
			if cutNode {
				r += v2LRCut
			}
			if f.ttPv {
				r -= v2LRTTPv
				if ttHit && ttScore > alpha && ttDepth >= depth {
					r -= v2LRTTPvGood
				}
			}
			if pvNode {
				r -= v2LRPV
			}
			if givesCheck {
				r -= v2LRCheck
			}
			if !improving {
				r += v2LRImprove
			}
			if quiet && ttCapture {
				r += v2LRTTCapture
			}
			if child.cutoffs > 2 {
				r += v2LRCutoffs
			}
			if quiet {
				r -= hist * 1024 / v2LRHistQuiet
			} else {
				r -= hist * 1024 / v2LRHistNoisy
			}
			r -= v2LRCorr * v2Abs(f.corr) / 256
			reduced := max(1, min(newDepth-r/1024, newDepth+1+b2i(pvNode)))
			child.priorRed = max(0, r)
			score = -s.search(pos, info, reduced, ply+1, -alpha-1, -alpha, true)
			child.priorRed = 0
			if score > alpha && reduced < newDepth && !info.Stopped {
				if score > bestScore+v2LRDeeper+2*newDepth {
					newDepth++
				} else if score < bestScore+newDepth {
					newDepth--
				}
				if reduced < newDepth {
					score = -s.search(pos, info, newDepth, ply+1, -alpha-1, -alpha, !cutNode)
				}
				if quiet && !info.Stopped {
					if score > alpha {
						s.updateCont(ply, move, v2HistBonus(newDepth))
					} else {
						s.updateCont(ply, move, -v2HistMalus(newDepth))
					}
				}
			}
		} else if !pvNode || moveCount > 1 {
			d := newDepth
			if v2LRNoTTCutRed != 0 && cutNode && ttMove == EmptyMove && d > 1 {
				d--
			}
			score = -s.search(pos, info, d, ply+1, -alpha-1, -alpha, !cutNode)
		}
		if pvNode && !info.Stopped && (moveCount == 1 || score > alpha) {
			score = -s.search(pos, info, newDepth, ply+1, -beta, -alpha, false)
		}
		info.evaluator.mustPop()
		pos.UnMakeMove(move, tag, ep, hc)
		if info.Stopped {
			return 0
		}
		if !info.countLegacyNode() {
			info.Stopped = true
			return 0
		}

		if score > bestScore {
			bestScore = score
			if score > alpha {
				bestMove = move
				if root {
					s.rootBest = move
					s.rootNodes = info.Nodes - nodesBefore
				}
				if score >= beta {
					f.cutoffs++
					break
				}
				alpha = score
				if v2AlphaRaise != 0 && depth > 2 && depth < v2AlphaRaiseMaxD && v2Abs(score) < MATE_IN_MAX {
					depth--
				}
			}
		}
	}

	if moveCount == 0 {
		if excluded != EmptyMove {
			return alpha
		}
		if inCheck {
			return -MATE_VALUE + ply
		}
		return 0
	}

	// History updates.
	if bestScore >= beta && bestMove != EmptyMove {
		bd := origDepth + b2i(bestScore > beta+v2HistBoostCP)
		bonus, malus := v2HistBonus(bd), v2HistMalus(bd)
		if v2Quiet(bestMove) {
			if !(moveCount == 1 && origDepth <= 3) {
				s.updateQuiet(p, pos, ply, bestMove, bonus)
				for i := 0; i < p.nQuiets; i++ {
					if q := p.quiets[i]; q != bestMove {
						s.updateQuiet(p, pos, ply, q, -malus)
					}
				}
			}
			f.killerStore = bestMove
			if pm := f.move; pm != EmptyMove {
				s.hist.counter[pm.MovingPiece()][pm.Destination()] = bestMove
			}
		} else {
			s.updateCapture(bestMove, bonus)
		}
		for i := 0; i < p.nNoisy; i++ {
			if c := p.noisy[i]; c != bestMove {
				s.updateCapture(c, -malus)
			}
		}
	} else if bestScore <= alphaOrig && !root && f.mainHist != nil {
		// Everything here failed low, so the opponent's quiet move that led here was good: reward it.
		b := v2HistBonus(origDepth) / 2
		v2Gravity(f.mainHist, b)
		s.updateCont(ply-1, f.move, b)
	}

	// Fail-medium: pull a non-PV cutoff score toward beta, weighting beta by v2FailMediumW/16 plies of depth.
	if !pvNode && bestScore >= beta && v2FailMedium != 0 && origDepth > 2 && v2Abs(bestScore) < MATE_IN_MAX && v2Abs(beta) < MATE_IN_MAX {
		bestScore = (bestScore*origDepth*16 + beta*v2FailMediumW) / (origDepth*16 + v2FailMediumW)
	}

	if excluded == EmptyMove {
		bound := Exact
		if bestScore >= beta {
			bound = LowerBound
		} else if bestScore <= alphaOrig {
			bound = UpperBound
		}
		info.tt.Set(key, bestMove, scoreToTT(bestScore, ply), int8(min(origDepth, 127)), bound, f.ttPv)
		if !inCheck && (bestMove == EmptyMove || v2Quiet(bestMove)) && v2Abs(bestScore) < MATE_IN_MAX &&
			!(bound == LowerBound && bestScore <= f.staticEval) && !(bound == UpperBound && bestScore >= f.staticEval) {
			s.corr.update(stm, &keys, f.move, prev.move, bestScore-f.staticEval, origDepth)
		}
	}
	return bestScore
}

func (s *v2State) probCut(pos *Position, info *SearchInfo, f *v2Frame, p *v2Picker, key uint64, depth, ply, pcBeta int, cutNode bool) (int, bool) {
	n := GenerateCapturesIntoBuffer(pos, p.moves[:])
	threshold := pcBeta - f.staticEval
	child := s.fr(ply + 1)
	for i := 0; i < n; i++ { // generation order; sorting by victim value measured no better (11/30 bisect)
		m := p.moves[i]
		if pt := m.PromoType(); pt != NoType && pt != Queen {
			continue
		}
		if staticExchangeEvaluation(pos, m) < threshold {
			continue
		}
		em := info.evaluator.mustPrepareMove(pos, m)
		ep, tag, hc, _ := pos.MakeMove(m)
		if isInCheck(pos, m.MovingPiece().Color()) {
			pos.UnMakeMove(m, tag, ep, hc)
			continue
		}
		if !info.startChild() {
			pos.UnMakeMove(m, tag, ep, hc)
			info.Stopped = true
			return 0, false
		}
		info.evaluator.mustPushMadeMove(pos, em, m, tag, ep, hc)
		child.move, child.cont, child.mainHist, child.isNull = m, &s.hist.cont[m.MovingPiece()][m.Destination()], nil, false
		child.doubleExt = f.doubleExt
		v := -s.qsearch(pos, info, ply+1, -pcBeta, -pcBeta+1)
		if v >= pcBeta && !info.Stopped {
			v = -s.search(pos, info, depth-4, ply+1, -pcBeta, -pcBeta+1, !cutNode)
		}
		info.evaluator.mustPop()
		pos.UnMakeMove(m, tag, ep, hc)
		if info.Stopped {
			return 0, false
		}
		if !info.countLegacyNode() {
			info.Stopped = true
			return 0, false
		}
		if v >= pcBeta {
			info.tt.Set(key, m, scoreToTT(v, ply), int8(depth-3), LowerBound, f.ttPv)
			return v, true
		}
	}
	return 0, false
}

// ---------------------------------------------------------------------------------------------------------------
// Quiescence.

func (s *v2State) qsearch(pos *Position, info *SearchInfo, ply, alpha, beta int) int {
	if !info.countLegacyNode() {
		info.Stopped = true
		return 0
	}
	if info.Stopped || s.poll(info) {
		return 0
	}
	info.QNodes++
	pvNode := beta-alpha > 1
	if ply > info.SelDepth {
		info.SelDepth = ply
	}
	hash := pos.Hash()
	if score, draw := searchDrawScore(pos, ply, hash, info); draw {
		return score
	}
	inCheck := pos.IsInCheck()
	if ply >= v2MaxPly || s.top >= v2Pickers {
		if inCheck {
			return 0
		}
		return v2ClampEval(info.evaluator.searchStaticEval(pos))
	}
	f := s.fr(ply)
	stm := pos.Turn()
	key := s.key(hash, pos.HalfMoveClock)
	ttMove, ttScore, ttBound, ttHit := EmptyMove, 0, NodeType(0), false
	if m, sc, _, b, hit, _ := info.tt.Get(key); hit {
		ttMove, ttScore, ttBound, ttHit = m, scoreFromTT(sc, ply), b, true
	}
	// The same 50-move guard as the main search's TT cutoff: near the draw line a stored score may be stale.
	if !pvNode && ttHit && pos.HalfMoveClock < 90 &&
		(ttBound == Exact || (ttBound == LowerBound && ttScore >= beta) || (ttBound == UpperBound && ttScore <= alpha)) {
		return ttScore
	}

	bestScore := -v2Inf
	eval := v2NoEval
	if !inCheck {
		keys := v2CorrKeysOf(&pos.Board)
		raw := s.rawEval(pos, info, key)
		f.corr = s.corr.value(stm, &keys, f.move, s.fr(ply-1).move)
		f.staticEval = v2ClampEval(raw + f.corr)
		eval = f.staticEval
		if ttHit && v2Abs(ttScore) < MATE_IN_MAX &&
			(ttBound == Exact || (ttBound == LowerBound && ttScore > eval) || (ttBound == UpperBound && ttScore < eval)) {
			eval = ttScore
		}
		if eval >= beta {
			if !ttHit {
				info.tt.Set(key, EmptyMove, scoreToTT(eval, ply), 0, LowerBound, false)
			}
			return eval
		}
		if eval > alpha {
			alpha = eval
		}
		bestScore = eval
	} else {
		f.staticEval = v2NoEval
	}

	savedRep := info.RepStackLen
	if savedRep < len(info.RepStack) {
		info.RepStack[savedRep] = hash
		info.RepStackLen = savedRep + 1
	}
	p := &s.pickers[s.top]
	s.top++
	score := s.qloop(pos, info, f, p, key, ply, alpha, beta, bestScore, eval, inCheck, pvNode, ttMove)
	s.top--
	info.RepStackLen = savedRep
	return score
}

func (s *v2State) qloop(pos *Position, info *SearchInfo, f *v2Frame, p *v2Picker, key uint64, ply, alpha, beta, bestScore, eval int, inCheck, pvNode bool, ttMove Move) int {
	stm := pos.Turn()
	var n int
	if inCheck {
		n = GenerateMovesIntoBuffer(pos, p.moves[:])
	} else {
		n = GenerateCapturesIntoBuffer(pos, p.moves[:])
		n += appendQuietPromotions(pos, p.moves[n:])
	}
	k := 0
	for i := 0; i < n; i++ {
		m := p.moves[i]
		pt := m.PromoType()
		if pt != NoType && pt != Queen && !inCheck {
			continue
		}
		sc := 0
		if m == ttMove {
			sc = 1 << 24
		} else if m.IsCapture() || pt != NoType {
			sc = 1<<20 + v2CaptValueMul*v2PieceValue[v2CapturedType(m)] + s.captHist(m)
			if pt == Queen {
				sc += v2CaptValueMul * 900
			}
		} else {
			sc = int(s.hist.main[stm][m.Source()][m.Destination()][0])
		}
		p.moves[k], p.scores[k] = m, int32(sc)
		k++
	}
	n = k
	child := s.fr(ply + 1)
	futilityBase := eval + v2QFutility
	bestMove := EmptyMove
	legal := 0
	for i := 0; i < n; i++ {
		best := i
		for j := i + 1; j < n; j++ {
			if p.scores[j] > p.scores[best] {
				best = j
			}
		}
		p.moves[i], p.moves[best] = p.moves[best], p.moves[i]
		p.scores[i], p.scores[best] = p.scores[best], p.scores[i]
		m := p.moves[i]
		if m.IsCastle() && !isLegalCastle(pos, m) {
			continue
		}
		if !inCheck {
			gain := v2PieceValue[v2CapturedType(m)]
			if m.PromoType() == NoType && futilityBase+gain <= alpha && !wave2GivesCheck(&pos.Board, m) {
				bestScore = max(bestScore, futilityBase+gain)
				continue
			}
			if !seeNonLosingByMVV(m) && staticExchangeEvaluation(pos, m) < v2QSEE {
				continue
			}
		}
		em := info.evaluator.mustPrepareMove(pos, m)
		ep, tag, hc, _ := pos.MakeMove(m)
		if isInCheck(pos, m.MovingPiece().Color()) {
			pos.UnMakeMove(m, tag, ep, hc)
			continue
		}
		if !info.startChild() {
			pos.UnMakeMove(m, tag, ep, hc)
			info.Stopped = true
			return 0
		}
		info.evaluator.mustPushMadeMove(pos, em, m, tag, ep, hc)
		legal++
		child.move, child.cont, child.mainHist, child.isNull = m, &s.hist.cont[m.MovingPiece()][m.Destination()], nil, false
		score := -s.qsearch(pos, info, ply+1, -beta, -alpha)
		info.evaluator.mustPop()
		pos.UnMakeMove(m, tag, ep, hc)
		if info.Stopped {
			return 0
		}
		if score > bestScore {
			bestScore = score
			if score > alpha {
				bestMove = m
				if score >= beta {
					break
				}
				alpha = score
			}
		}
	}
	if inCheck && legal == 0 {
		return -MATE_VALUE + ply
	}
	bound := UpperBound
	if bestScore >= beta {
		bound = LowerBound
	} else if pvNode && bestMove != EmptyMove {
		bound = Exact
	}
	// qsearch stores even over deeper entries; keeping them measured no better (11/30 bisect).
	info.tt.Set(key, bestMove, scoreToTT(bestScore, ply), 0, bound, false)
	return bestScore
}

// ---------------------------------------------------------------------------------------------------------------
// Root: iterative deepening with aspiration windows.

func (s *v2State) prepare(info *SearchInfo) {
	v2EnsureLMR()
	s.ttRule50 = NNUERule50 != 0 && info.evaluator.Identity().backend != evaluatorBackendHCE
	s.nmpMinPly = 0
	s.top = 0
	s.lastPoll = info.Nodes
	for i := range s.frames {
		f := &s.frames[i]
		f.move, f.cont, f.mainHist, f.staticEval, f.corr = EmptyMove, nil, nil, v2NoEval, 0
		f.excluded, f.inCheck, f.ttPv, f.isNull, f.cutoffs, f.doubleExt = EmptyMove, false, false, false, 0, 0
		f.priorRed = 0
	}
	if last := info.history.GetLastMovePlayed(); last != EmptyMove {
		f := s.fr(0)
		f.move = last
		f.cont = &s.hist.cont[last.MovingPiece()][last.Destination()]
	}
}

func v2IterativeDeepening(pos *Position, maxDepth int, callback DepthCallback, info *SearchInfo) {
	// A root with pseudo-legal moves but no legal one is checkmate or stalemate: report it with no move, as v1 does.
	legal := len(GenerateLegalMoves(pos))
	if legal == 0 {
		info.BestMove, info.BestScore = EmptyMove, 0
		if pos.IsInCheck() {
			info.BestScore = -MATE_VALUE
		}
		info.observeTermination(searchTerminationTerminal)
		return
	}
	// On a clock, a single legal reply cannot be improved by thinking: a short search still reports a score and PV.
	if legal == 1 && info.TimeManager != nil && info.TimeManager.timeControl == Tournament {
		maxDepth = min(maxDepth, 4)
	}
	// Depth 1 always finishes (it takes microseconds): the clock checks below start at depth 2, so a nearly empty
	// clock still plays a searched move rather than the UCI layer's first-legal-move fallback.
	s := info.history.v2state()
	s.prepare(info)
	previous := 0
	terminal := false
	for depth := 1; depth <= maxDepth && !info.Stopped; depth++ {
		if info.shouldStopForControl(NodeCountOnce != 0) {
			info.Stopped = true
			break
		}
		if info.TimeManager != nil {
			info.TimeManager.NewIteration()
		}
		info.SelDepth = depth
		info.RootDepth = depth
		if depth > 1 && info.checkSearchTime(depth, timeCheckIterationAdmission) {
			info.Stopped = true
			break
		}
		alpha, beta, delta := -v2Inf, v2Inf, 0
		if depth >= 4 {
			delta = v2AspBase + previous*previous/v2AspAvgDiv
			alpha, beta = max(-v2Inf, previous-delta), min(v2Inf, previous+delta)
		}
		attempts, failHigh := 0, 0
		score := 0
		complete := false
		attemptStart := info.Nodes
		for !info.Stopped {
			attempts++
			if depth > 1 && info.checkSearchTime(depth, timeCheckActiveSearch) {
				info.Stopped = true
				break
			}
			s.rootBest = EmptyMove
			attemptStart = info.Nodes
			score = s.search(pos, info, max(1, depth-failHigh), 0, alpha, beta, false)
			if info.Stopped {
				break
			}
			if score <= alpha && alpha > -v2Inf {
				beta = (alpha + beta) / 2
				alpha = max(-v2Inf, score-delta)
				failHigh = 0
				info.AspFailLows++
			} else if score >= beta && beta < v2Inf {
				beta = min(v2Inf, score+delta)
				failHigh = min(failHigh+1, 3)
				info.AspFailHighs++
			} else {
				complete = true
				break
			}
			delta += delta * v2AspWiden / 100
		}
		if !complete || s.rootBest == EmptyMove {
			// Stopped inside depth 1: a fully searched root move that raised alpha beats the UCI layer's
			// first-legal-move fallback.
			if depth == 1 && info.BestMove == EmptyMove && s.rootBest != EmptyMove {
				info.BestMove = s.rootBest
			}
			break
		}
		changed := s.rootBest != info.BestMove
		if changed && depth > 1 {
			info.RootBestMoveChanges++
		}
		info.BestMove, info.BestScore = s.rootBest, score
		previous = score
		if info.TimeManager != nil {
			total := info.Nodes - attemptStart
			frac := 0.0
			if total > 0 {
				frac = float64(s.rootNodes) / float64(total)
			}
			info.TimeManager.ReportCompletedIteration(changed, attempts == 1, frac, score)
			info.TimeManager.observeCompletedIteration(depth, attempts)
		}
		info.Depth = depth
		info.publishNodesIfDue(true)
		if callback != nil {
			refreshSearchReport(pos, info)
			callback(info)
		}
		const mateStopMargin = 5
		if depth > mateStopMargin && !(sf17FullNodeBudget && info.maxNodes > 0) &&
			(score >= MATE_VALUE-(depth-mateStopMargin) || score <= -MATE_VALUE+(depth-mateStopMargin)) {
			terminal = true
			break
		}
	}
	if !info.Stopped {
		reason := searchTerminationDepthComplete
		if terminal {
			reason = searchTerminationTerminal
		}
		info.observeTermination(reason)
	}
}
