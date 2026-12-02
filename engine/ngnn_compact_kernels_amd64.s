//go:build amd64 && amd64.v3 && !purego && !race

#include "textflag.h"

// NGN-owned compact accumulator kernels. Word operations wrap, never saturate.
// Widths are multiples of 16, so AVX-512 blocks can have a single 16-word tail.

TEXT ·ngnn16AddRow(SB), NOSPLIT, $0-48
	MOVQ acc_base+0(FP), DI
	MOVQ acc_base+0(FP), SI
	MOVQ row_base+24(FP), R8
	MOVQ row_len+32(FP), CX
	CMPB ·ngnn16UseAVX512(SB), $0
	JNE CompactAddRow_zmm
CompactAddRow_loop:
	VMOVDQU (SI), Y0
	VMOVDQU (R8), Y1
	VPADDW Y1, Y0, Y0
	VMOVDQU Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, R8
	SUBQ $16, CX
	JNZ CompactAddRow_loop
	VZEROUPPER
	RET

CompactAddRow_zmm:
	XORL AX, AX
	CMPQ CX, $32
	JB CompactAddRow_zmmTail
CompactAddRow_zmmLoop:
	VMOVDQU16 (SI)(AX*2), Z0
	VPADDW (R8)(AX*2), Z0, Z0
	VMOVDQU16 Z0, (DI)(AX*2)
	ADDQ $32, AX
	SUBQ $32, CX
	CMPQ CX, $32
	JAE CompactAddRow_zmmLoop
CompactAddRow_zmmTail:
	TESTQ CX, CX
	JE CompactAddRow_zmmDone
	MOVL $0xffff, CX
	KMOVD CX, K1
	VMOVDQU16 (SI)(AX*2), K1, Z0
	VPADDW (R8)(AX*2), Z0, K1, Z0
	VMOVDQU16 Z0, K1, (DI)(AX*2)
CompactAddRow_zmmDone:
	VZEROUPPER
	RET

TEXT ·ngnn16SubRow(SB), NOSPLIT, $0-48
	MOVQ acc_base+0(FP), DI
	MOVQ acc_base+0(FP), SI
	MOVQ row_base+24(FP), R8
	MOVQ row_len+32(FP), CX
	CMPB ·ngnn16UseAVX512(SB), $0
	JNE CompactSubRow_zmm
CompactSubRow_loop:
	VMOVDQU (SI), Y0
	VMOVDQU (R8), Y1
	VPSUBW Y1, Y0, Y0
	VMOVDQU Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, R8
	SUBQ $16, CX
	JNZ CompactSubRow_loop
	VZEROUPPER
	RET

CompactSubRow_zmm:
	XORL AX, AX
	CMPQ CX, $32
	JB CompactSubRow_zmmTail
CompactSubRow_zmmLoop:
	VMOVDQU16 (SI)(AX*2), Z0
	VPSUBW (R8)(AX*2), Z0, Z0
	VMOVDQU16 Z0, (DI)(AX*2)
	ADDQ $32, AX
	SUBQ $32, CX
	CMPQ CX, $32
	JAE CompactSubRow_zmmLoop
CompactSubRow_zmmTail:
	TESTQ CX, CX
	JE CompactSubRow_zmmDone
	MOVL $0xffff, CX
	KMOVD CX, K1
	VMOVDQU16 (SI)(AX*2), K1, Z0
	VPSUBW (R8)(AX*2), Z0, K1, Z0
	VMOVDQU16 Z0, K1, (DI)(AX*2)
CompactSubRow_zmmDone:
	VZEROUPPER
	RET

TEXT ·ngnn16MoveRows(SB), NOSPLIT, $0-96
	MOVQ dst_base+0(FP), DI
	MOVQ src_base+24(FP), SI
	MOVQ remove_base+48(FP), R8
	MOVQ add_base+72(FP), R9
	MOVQ add_len+80(FP), CX
	CMPB ·ngnn16UseAVX512(SB), $0
	JNE CompactMoveRows_zmm
CompactMoveRows_loop:
	VMOVDQU (SI), Y0
	VMOVDQU (R8), Y1
	VPSUBW Y1, Y0, Y0
	VMOVDQU (R9), Y1
	VPADDW Y1, Y0, Y0
	VMOVDQU Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, R8
	ADDQ $32, R9
	SUBQ $16, CX
	JNZ CompactMoveRows_loop
	VZEROUPPER
	RET

CompactMoveRows_zmm:
	XORL AX, AX
	CMPQ CX, $32
	JB CompactMoveRows_zmmTail
CompactMoveRows_zmmLoop:
	VMOVDQU16 (SI)(AX*2), Z0
	VPSUBW (R8)(AX*2), Z0, Z0
	VPADDW (R9)(AX*2), Z0, Z0
	VMOVDQU16 Z0, (DI)(AX*2)
	ADDQ $32, AX
	SUBQ $32, CX
	CMPQ CX, $32
	JAE CompactMoveRows_zmmLoop
CompactMoveRows_zmmTail:
	TESTQ CX, CX
	JE CompactMoveRows_zmmDone
	MOVL $0xffff, CX
	KMOVD CX, K1
	VMOVDQU16 (SI)(AX*2), K1, Z0
	VPSUBW (R8)(AX*2), Z0, K1, Z0
	VPADDW (R9)(AX*2), Z0, K1, Z0
	VMOVDQU16 Z0, K1, (DI)(AX*2)
CompactMoveRows_zmmDone:
	VZEROUPPER
	RET

TEXT ·ngnn16MovePair(SB), NOSPLIT, $0-144
	MOVQ dst_base+0(FP), DI
	MOVQ src_base+24(FP), SI
	MOVQ removeUs_base+48(FP), R8
	MOVQ addUs_base+72(FP), R9
	MOVQ removeThem_base+96(FP), R10
	MOVQ addThem_base+120(FP), R11
	MOVQ addUs_len+80(FP), CX
	LEAQ (DI)(CX*2), R12
	LEAQ (SI)(CX*2), R13
	CMPB ·ngnn16UseAVX512(SB), $0
	JNE CompactMovePair_zmm
CompactMovePair_loop:
	VMOVDQU (SI), Y0
	VMOVDQU (R13), Y2
	VMOVDQU (R8), Y1
	VMOVDQU (R10), Y3
	VPSUBW Y1, Y0, Y0
	VPSUBW Y3, Y2, Y2
	VMOVDQU (R9), Y1
	VMOVDQU (R11), Y3
	VPADDW Y1, Y0, Y0
	VPADDW Y3, Y2, Y2
	VMOVDQU Y0, (DI)
	VMOVDQU Y2, (R12)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, R12
	ADDQ $32, R13
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	ADDQ $32, R11
	SUBQ $16, CX
	JNZ CompactMovePair_loop
	VZEROUPPER
	RET

CompactMovePair_zmm:
	XORL AX, AX
	CMPQ CX, $32
	JB CompactMovePair_zmmTail
CompactMovePair_zmmLoop:
	VMOVDQU16 (SI)(AX*2), Z0
	VMOVDQU16 (R13)(AX*2), Z1
	VPSUBW (R8)(AX*2), Z0, Z0
	VPSUBW (R10)(AX*2), Z1, Z1
	VPADDW (R9)(AX*2), Z0, Z0
	VPADDW (R11)(AX*2), Z1, Z1
	VMOVDQU16 Z0, (DI)(AX*2)
	VMOVDQU16 Z1, (R12)(AX*2)
	ADDQ $32, AX
	SUBQ $32, CX
	CMPQ CX, $32
	JAE CompactMovePair_zmmLoop
CompactMovePair_zmmTail:
	TESTQ CX, CX
	JE CompactMovePair_zmmDone
	MOVL $0xffff, CX
	KMOVD CX, K1
	VMOVDQU16 (SI)(AX*2), K1, Z0
	VMOVDQU16 (R13)(AX*2), K1, Z1
	VPSUBW (R8)(AX*2), Z0, K1, Z0
	VPSUBW (R10)(AX*2), Z1, K1, Z1
	VPADDW (R9)(AX*2), Z0, K1, Z0
	VPADDW (R11)(AX*2), Z1, K1, Z1
	VMOVDQU16 Z0, K1, (DI)(AX*2)
	VMOVDQU16 Z1, K1, (R12)(AX*2)
CompactMovePair_zmmDone:
	VZEROUPPER
	RET

TEXT ·ngnn16CastleRows(SB), NOSPLIT, $0-144
	MOVQ dst_base+0(FP), DI
	MOVQ src_base+24(FP), SI
	MOVQ removeKing_base+48(FP), R8
	MOVQ removeRook_base+72(FP), R9
	MOVQ addKing_base+96(FP), R10
	MOVQ addRook_base+120(FP), R11
	MOVQ addRook_len+128(FP), CX
	CMPB ·ngnn16UseAVX512(SB), $0
	JNE CompactCastleRows_zmm
CompactCastleRows_loop:
	VMOVDQU (SI), Y0
	VMOVDQU (R8), Y1
	VPSUBW Y1, Y0, Y0
	VMOVDQU (R9), Y1
	VPSUBW Y1, Y0, Y0
	VMOVDQU (R10), Y1
	VPADDW Y1, Y0, Y0
	VMOVDQU (R11), Y1
	VPADDW Y1, Y0, Y0
	VMOVDQU Y0, (DI)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	ADDQ $32, R11
	SUBQ $16, CX
	JNZ CompactCastleRows_loop
	VZEROUPPER
	RET

CompactCastleRows_zmm:
	XORL AX, AX
	CMPQ CX, $32
	JB CompactCastleRows_zmmTail
CompactCastleRows_zmmLoop:
	VMOVDQU16 (SI)(AX*2), Z0
	VPSUBW (R8)(AX*2), Z0, Z0
	VPSUBW (R9)(AX*2), Z0, Z0
	VPADDW (R10)(AX*2), Z0, Z0
	VPADDW (R11)(AX*2), Z0, Z0
	VMOVDQU16 Z0, (DI)(AX*2)
	ADDQ $32, AX
	SUBQ $32, CX
	CMPQ CX, $32
	JAE CompactCastleRows_zmmLoop
CompactCastleRows_zmmTail:
	TESTQ CX, CX
	JE CompactCastleRows_zmmDone
	MOVL $0xffff, CX
	KMOVD CX, K1
	VMOVDQU16 (SI)(AX*2), K1, Z0
	VPSUBW (R8)(AX*2), Z0, K1, Z0
	VPSUBW (R9)(AX*2), Z0, K1, Z0
	VPADDW (R10)(AX*2), Z0, K1, Z0
	VPADDW (R11)(AX*2), Z0, K1, Z0
	VMOVDQU16 Z0, K1, (DI)(AX*2)
CompactCastleRows_zmmDone:
	VZEROUPPER
	RET

TEXT ·ngnn16CapturePair(SB), NOSPLIT, $0-192
	MOVQ dst_base+0(FP), DI
	MOVQ src_base+24(FP), SI
	MOVQ removeUs_base+48(FP), R8
	MOVQ captureUs_base+72(FP), R9
	MOVQ addUs_base+96(FP), R10
	MOVQ removeThem_base+120(FP), R11
	MOVQ captureThem_base+144(FP), R12
	MOVQ addThem_base+168(FP), R13
	MOVQ addUs_len+104(FP), CX
	LEAQ (DI)(CX*2), BX
	LEAQ (SI)(CX*2), DX
	CMPB ·ngnn16UseAVX512(SB), $0
	JNE CompactCapturePair_zmm
CompactCapturePair_loop:
	VMOVDQU (SI), Y0
	VMOVDQU (DX), Y2
	VPSUBW (R8), Y0, Y0
	VPSUBW (R11), Y2, Y2
	VPSUBW (R9), Y0, Y0
	VPSUBW (R12), Y2, Y2
	VPADDW (R10), Y0, Y0
	VPADDW (R13), Y2, Y2
	VMOVDQU Y0, (DI)
	VMOVDQU Y2, (BX)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, BX
	ADDQ $32, DX
	ADDQ $32, R8
	ADDQ $32, R9
	ADDQ $32, R10
	ADDQ $32, R11
	ADDQ $32, R12
	ADDQ $32, R13
	SUBQ $16, CX
	JNZ CompactCapturePair_loop
	VZEROUPPER
	RET

CompactCapturePair_zmm:
	XORL AX, AX
	CMPQ CX, $32
	JB CompactCapturePair_zmmTail
CompactCapturePair_zmmLoop:
	VMOVDQU16 (SI)(AX*2), Z0
	VMOVDQU16 (DX)(AX*2), Z1
	VPSUBW (R8)(AX*2), Z0, Z0
	VPSUBW (R11)(AX*2), Z1, Z1
	VPSUBW (R9)(AX*2), Z0, Z0
	VPSUBW (R12)(AX*2), Z1, Z1
	VPADDW (R10)(AX*2), Z0, Z0
	VPADDW (R13)(AX*2), Z1, Z1
	VMOVDQU16 Z0, (DI)(AX*2)
	VMOVDQU16 Z1, (BX)(AX*2)
	ADDQ $32, AX
	SUBQ $32, CX
	CMPQ CX, $32
	JAE CompactCapturePair_zmmLoop
CompactCapturePair_zmmTail:
	TESTQ CX, CX
	JE CompactCapturePair_zmmDone
	MOVL $0xffff, CX
	KMOVD CX, K1
	VMOVDQU16 (SI)(AX*2), K1, Z0
	VMOVDQU16 (DX)(AX*2), K1, Z1
	VPSUBW (R8)(AX*2), Z0, K1, Z0
	VPSUBW (R11)(AX*2), Z1, K1, Z1
	VPSUBW (R9)(AX*2), Z0, K1, Z0
	VPSUBW (R12)(AX*2), Z1, K1, Z1
	VPADDW (R10)(AX*2), Z0, K1, Z0
	VPADDW (R13)(AX*2), Z1, K1, Z1
	VMOVDQU16 Z0, K1, (DI)(AX*2)
	VMOVDQU16 Z1, K1, (BX)(AX*2)
CompactCapturePair_zmmDone:
	VZEROUPPER
	RET

// Form the signed pairwise products for both perspectives at one offset.
#define COMPACT_OUTPUT_YMM(offset) \
	VMOVDQU offset(SI)(AX*2), Y2; \
	VMOVDQU offset(DI)(AX*2), Y1; \
	VPMAXSW Y5, Y2, Y2; \
	VPMAXSW Y5, Y1, Y1; \
	VPMINSW Y4, Y2, Y2; \
	VPMINSW Y4, Y1, Y1; \
	VPMULLW offset(R8)(AX*2), Y2, Y3; \
	VPMULLW offset(R9)(AX*2), Y1, Y0; \
	VPMADDWD Y2, Y3, Y3; \
	VPMADDWD Y1, Y0, Y0

#define COMPACT_OUTPUT_ZMM(offset) \
	VMOVDQU16 offset(SI)(AX*2), Z2; \
	VMOVDQU16 offset(DI)(AX*2), Z1; \
	VPMAXSW Z5, Z2, Z2; \
	VPMAXSW Z5, Z1, Z1; \
	VPMINSW Z4, Z2, Z2; \
	VPMINSW Z4, Z1, Z1; \
	VPMULLW offset(R8)(AX*2), Z2, Z3; \
	VPMULLW offset(R9)(AX*2), Z1, Z0; \
	VPMADDWD Z2, Z3, Z3; \
	VPMADDWD Z1, Z0, Z0

TEXT ·ngnn16OutputSmall(SB), NOSPLIT, $0-80
	MOVQ us_base+0(FP), SI
	MOVQ them_base+24(FP), DI
	MOVQ weights_base+48(FP), R8
	MOVQ us_len+8(FP), CX
	LEAQ (R8)(CX*2), R9
	XORL AX, AX
	MOVQ CX, DX
	CMPB ·ngnn16UseAVX512(SB), $0
	JNE CompactOutputSmall_zmm

	VPXOR Y5, Y5, Y5
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y8, Y8, Y8
	VPXOR Y9, Y9, Y9
	MOVL $255, BX
	MOVD BX, X4
	VPBROADCASTW X4, Y4
	ANDQ $-32, DX
	JZ CompactOutputSmall_ymmTail
CompactOutputSmall_ymmLoop:
	COMPACT_OUTPUT_YMM(0)
	VPADDD Y3, Y6, Y6
	VPADDD Y0, Y7, Y7
	COMPACT_OUTPUT_YMM(32)
	VPADDD Y3, Y8, Y8
	VPADDD Y0, Y9, Y9
	ADDQ $32, AX
	CMPQ AX, DX
	JB CompactOutputSmall_ymmLoop
CompactOutputSmall_ymmTail:
	CMPQ AX, CX
	JE CompactOutputSmall_ymmReduce
	COMPACT_OUTPUT_YMM(0)
	VPADDD Y3, Y6, Y6
	VPADDD Y0, Y7, Y7
CompactOutputSmall_ymmReduce:
	// Each perspective has at most 2048/8 products per lane after merging.
	// Widen before combining perspectives and reducing across lanes.
	VPADDD Y8, Y6, Y6
	VPADDD Y9, Y7, Y7
	VPMOVSXDQ X6, Y0
	VEXTRACTI128 $1, Y6, X1
	VPMOVSXDQ X1, Y1
	VPMOVSXDQ X7, Y2
	VEXTRACTI128 $1, Y7, X3
	VPMOVSXDQ X3, Y3
	VPADDQ Y1, Y0, Y0
	VPADDQ Y3, Y2, Y2
	VPADDQ Y2, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPADDQ X1, X0, X0
	VPSHUFD $0x4e, X0, X1
	VPADDQ X1, X0, X0
	MOVQ X0, AX
	MOVQ AX, ret+72(FP)
	VZEROUPPER
	RET

CompactOutputSmall_zmm:
	VPXORD Z5, Z5, Z5
	VPXORD Z6, Z6, Z6
	VPXORD Z7, Z7, Z7
	VPXORD Z8, Z8, Z8
	VPXORD Z9, Z9, Z9
	MOVL $255, BX
	VPBROADCASTW BX, Z4
	ANDQ $-64, DX
	JZ CompactOutputSmall_zmmTail
CompactOutputSmall_zmmLoop:
	COMPACT_OUTPUT_ZMM(0)
	VPADDD Z3, Z6, Z6
	VPADDD Z0, Z7, Z7
	COMPACT_OUTPUT_ZMM(64)
	VPADDD Z3, Z8, Z8
	VPADDD Z0, Z9, Z9
	ADDQ $64, AX
	CMPQ AX, DX
	JB CompactOutputSmall_zmmLoop
CompactOutputSmall_zmmTail:
	SUBQ AX, CX
	CMPQ CX, $32
	JB CompactOutputSmall_zmmHalf
	COMPACT_OUTPUT_ZMM(0)
	VPADDD Z3, Z6, Z6
	VPADDD Z0, Z7, Z7
	ADDQ $32, AX
	SUBQ $32, CX
CompactOutputSmall_zmmHalf:
	TESTQ CX, CX
	JE CompactOutputSmall_zmmReduce
	// VEX writes zero the upper lanes of Z3 and Z0. Read just 16 words.
	COMPACT_OUTPUT_YMM(0)
	VPADDD Z3, Z6, Z6
	VPADDD Z0, Z7, Z7
CompactOutputSmall_zmmReduce:
	// A lane across both perspectives sums at most 2*2048/16 products.
	// 256*255*255*128 < 2^31. Widen before the horizontal sum.
	VPADDD Z8, Z6, Z6
	VPADDD Z9, Z7, Z7
	VPADDD Z7, Z6, Z6
	VEXTRACTI64X4 $1, Z6, Y1
	VPMOVSXDQ Y6, Z0
	VPMOVSXDQ Y1, Z1
	VPADDQ Z1, Z0, Z0
	VEXTRACTI64X4 $1, Z0, Y1
	VPADDQ Y1, Y0, Y0
	VEXTRACTI128 $1, Y0, X1
	VPADDQ X1, X0, X0
	VPSHUFD $0x4e, X0, X1
	VPADDQ X1, X0, X0
	MOVQ X0, AX
	MOVQ AX, ret+72(FP)
	VZEROUPPER
	RET

#undef COMPACT_OUTPUT_YMM
#undef COMPACT_OUTPUT_ZMM

// Require AVX-512F and AVX-512BW plus OS support for XMM, YMM, opmask,
// upper ZMM and ZMM16-31 state. The compact kernels use only F/BW and AVX2.
TEXT ·ngnn16HasAVX512(SB), NOSPLIT, $0-1
	XORL AX, AX
	CPUID
	CMPL AX, $7
	JB noAVX512
	MOVL $1, AX
	CPUID
	ANDL $0x18000000, CX // OSXSAVE and AVX
	CMPL CX, $0x18000000
	JNE noAVX512
	XORL CX, CX
	XGETBV
	ANDL $0xe6, AX
	CMPL AX, $0xe6
	JNE noAVX512
	MOVL $7, AX
	XORL CX, CX
	CPUID
	ANDL $0x40010000, BX // AVX-512BW and AVX-512F
	CMPL BX, $0x40010000
	JNE noAVX512
	MOVB $1, ret+0(FP)
	RET
noAVX512:
	MOVB $0, ret+0(FP)
	RET

// Accumulate all changed rows into a column block before storing it.
TEXT ·ngnn16RefreshRowsAVX512(SB), NOSPLIT, $0-72
	MOVQ acc_base+0(FP), DI
	MOVQ acc_len+8(FP), CX
	MOVQ removed_base+24(FP), R8
	MOVQ removed_len+32(FP), R9
	MOVQ added_base+48(FP), R10
	MOVQ added_len+56(FP), R11
	XORL AX, AX
	MOVL $-1, BX
	KMOVD BX, K1
refreshBlock:
	CMPQ CX, $32
	JAE refreshLoad
	MOVL $0xffff, BX
	KMOVD BX, K1
refreshLoad:
	VMOVDQU16 (DI)(AX*2), K1, Z0
	XORL BX, BX
refreshRemove:
	CMPQ BX, R9
	JAE refreshAdded
	MOVQ (R8)(BX*8), DX
	VPSUBW (DX)(AX*2), Z0, K1, Z0
	INCQ BX
	JMP refreshRemove
refreshAdded:
	XORL BX, BX
refreshAdd:
	CMPQ BX, R11
	JAE refreshStore
	MOVQ (R10)(BX*8), DX
	VPADDW (DX)(AX*2), Z0, K1, Z0
	INCQ BX
	JMP refreshAdd
refreshStore:
	VMOVDQU16 Z0, K1, (DI)(AX*2)
	ADDQ $32, AX
	SUBQ $32, CX
	JG refreshBlock
	VZEROUPPER
	RET
