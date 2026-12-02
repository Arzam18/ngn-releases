//go:build amd64 && !purego && !race

#include "textflag.h"

// Check the CPU and OS YMM-state support without executing an AVX instruction.
TEXT ·ngnn7CPUAVX2(SB), NOSPLIT, $0-1
	MOVB $0, ret+0(FP)
	XORL AX, AX
	CPUID
	CMPL AX, $7
	JB ngnn7_no_avx2
	MOVL $1, AX
	CPUID
	ANDL $0x18000000, CX  // AVX and OSXSAVE
	CMPL CX, $0x18000000
	JNE ngnn7_no_avx2
	XORL CX, CX
	XGETBV
	ANDL $6, AX           // XMM and YMM state
	CMPL AX, $6
	JNE ngnn7_no_avx2
	MOVL $7, AX
	XORL CX, CX
	CPUID
	SHRL $5, BX
	ANDL $1, BX
	MOVB BL, ret+0(FP)
ngnn7_no_avx2:
	RET

#define ACTIVATE(src, dst) \
	VPMAXSW src, Y0, dst; \
	VPMINSW Y1, dst, dst; \
	VPMULLW dst, dst, dst; \
	VPSRLW $9, dst, dst

// Each perspective has H signed int16 lanes. Clamped squares fit uint16.
TEXT ·ngnn7ActivateAVX2(SB), NOSPLIT, $0-24
	MOVQ dst+0(FP), DI
	MOVQ accum+8(FP), SI
	MOVQ width+16(FP), CX
	VPXOR Y0, Y0, Y0
	MOVL $255, AX
	VMOVD AX, X1
	VPBROADCASTW X1, Y1
	TESTQ $16, CX
	JZ ngnn7_activate_pairs
	ACTIVATE((SI), Y2)
	VEXTRACTI128 $1, Y2, X3
	VPACKUSWB X3, X2, X2
	VMOVDQU X2, (DI)
	ADDQ $32, SI
	ADDQ $16, DI
	SUBQ $16, CX
	JZ ngnn7_activate_done
ngnn7_activate_pairs:
	ACTIVATE((SI), Y2)
	ACTIVATE(32(SI), Y3)
	VPACKUSWB Y3, Y2, Y2
	VPERMQ $0xd8, Y2, Y2
	VMOVDQU Y2, (DI)
	ADDQ $64, SI
	ADDQ $32, DI
	SUBQ $32, CX
	JNZ ngnn7_activate_pairs
ngnn7_activate_done:
	VZEROUPPER
	RET

// Unsigned activations are at most 127. Even two products at -128
// fit signed int16, so VPMADDUBSW never saturates. Combine pairs into
// int32 groups of four before accumulating across input blocks.
#define L1_DOT(offset, dst) \
	VPMADDUBSW offset(SI), Y8, Y9; \
	VPMADDWD Y10, Y9, Y9; \
	VPADDD Y9, dst, dst

TEXT ·ngnn7L1AVX2(SB), NOSPLIT, $0-32
	MOVQ inputs+0(FP), DI
	MOVQ weights+8(FP), SI
	MOVQ width+16(FP), CX
	MOVQ sums+24(FP), DX
	MOVL $1, AX
	VMOVD AX, X10
	VPBROADCASTW X10, Y10
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	VPXOR Y4, Y4, Y4
	VPXOR Y5, Y5, Y5
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
ngnn7_l1_block:
	VMOVDQU (DI), Y8
	L1_DOT(0, Y0)
	L1_DOT(32, Y1)
	L1_DOT(64, Y2)
	L1_DOT(96, Y3)
	L1_DOT(128, Y4)
	L1_DOT(160, Y5)
	L1_DOT(192, Y6)
	L1_DOT(224, Y7)
	ADDQ $32, DI
	ADDQ $256, SI
	SUBQ $32, CX
	JNZ ngnn7_l1_block
	VPHADDD Y1, Y0, Y0
	VPHADDD Y3, Y2, Y2
	VPHADDD Y5, Y4, Y4
	VPHADDD Y7, Y6, Y6
	VPHADDD Y2, Y0, Y0
	VPHADDD Y6, Y4, Y4
	VEXTRACTI128 $1, Y0, X1
	VEXTRACTI128 $1, Y4, X5
	VPADDD X1, X0, X0
	VPADDD X5, X4, X4
	VMOVDQU X0, (DX)
	VMOVDQU X4, 16(DX)
	VZEROUPPER
	RET

// Evaluate eight L2 neurons per iteration, then multiply their clipped
// activations by the corresponding eight signed output weights.
TEXT ·ngnn7L2OutputAVX2(SB), NOSPLIT, $0-36
	MOVQ a1+0(FP), DI
	MOVQ weights+8(FP), SI
	MOVQ bias+16(FP), DX
	MOVQ output+24(FP), R8
	VPBROADCASTQ (DI), Y0
	MOVL $1, AX
	VMOVD AX, X1
	VPBROADCASTW X1, Y1
	VPXOR Y2, Y2, Y2
	MOVL $127, AX
	VMOVD AX, X3
	VPBROADCASTD X3, Y3
	VPXOR Y4, Y4, Y4
	XORQ CX, CX
ngnn7_l2_block:
	VPMADDUBSW (SI), Y0, Y5
	VPMADDUBSW 32(SI), Y0, Y6
	VPMADDWD Y1, Y5, Y5
	VPMADDWD Y1, Y6, Y6
	VPHADDD Y6, Y5, Y5
	VPERMQ $0xd8, Y5, Y5
	VPADDD (DX)(CX*4), Y5, Y5
	VPSRAD $7, Y5, Y5
	VPMAXSD Y2, Y5, Y5
	VPMINSD Y3, Y5, Y5
	VPMOVSXBD (R8)(CX*1), Y6
	VPMULLD Y6, Y5, Y5
	VPADDD Y5, Y4, Y4
	ADDQ $64, SI
	ADDQ $8, CX
	CMPQ CX, $32
	JNE ngnn7_l2_block
	VEXTRACTI128 $1, Y4, X5
	VPADDD X5, X4, X4
	VPHADDD X4, X4, X4
	VPHADDD X4, X4, X4
	VMOVD X4, AX
	MOVL AX, ret+32(FP)
	VZEROUPPER
	RET

// Called only after the compact AVX-512 OS and CPU checks have passed.
TEXT ·ngnn7HasAVX512VNNI(SB), NOSPLIT, $0-1
	MOVL $7, AX
	XORL CX, CX
	CPUID
	SHRL $11, CX
	ANDL $1, CX
	MOVB CL, ret+0(FP)
	RET

// Each perspective has a positive multiple of 32 lanes. Within each weight
// block, adjacent 32-byte rows share a ZMM register with one copy of the
// activation in each half. Keep the dot products in int32 until after reduction
// and bias: even H=2048 gives |sum| <= 4096*127*128 + (1<<23).
TEXT ·ngnn7CompactL1AVX512(SB), NOSPLIT, $0-48
	MOVQ us+0(FP), DI
	MOVQ them+8(FP), R8
	MOVQ width+16(FP), CX
	MOVQ weights+24(FP), SI
	MOVQ bias+32(FP), DX
	MOVQ a1+40(FP), R9
	MOVQ CX, R10
	VPXORD Z0, Z0, Z0
	VPXORD Z1, Z1, Z1
	VPXORD Z2, Z2, Z2
	VPXORD Z3, Z3, Z3
	VPXORD Z4, Z4, Z4
	MOVL $255, AX
	VMOVD AX, X5
	VPBROADCASTW X5, Z5
ngnn7_compact_l1_block:
	VPMAXSW (DI), Z4, Z8
	VPMINSW Z5, Z8, Z8
	VPMULLW Z8, Z8, Z8
	VPSRLW $9, Z8, Z8
	VPMOVWB Z8, Y8
	VINSERTI64X4 $1, Y8, Z8, Z8
	VPDPBUSD (SI), Z8, Z0
	VPDPBUSD 64(SI), Z8, Z1
	VPDPBUSD 128(SI), Z8, Z2
	VPDPBUSD 192(SI), Z8, Z3
	ADDQ $64, DI
	ADDQ $256, SI
	SUBQ $32, CX
	JNZ ngnn7_compact_l1_block
	TESTQ R8, R8
	JZ ngnn7_compact_l1_reduce
	MOVQ R8, DI
	MOVQ R10, CX
	XORQ R8, R8
	JMP ngnn7_compact_l1_block

ngnn7_compact_l1_reduce:
	VEXTRACTI64X4 $1, Z0, Y4
	VEXTRACTI64X4 $1, Z1, Y5
	VEXTRACTI64X4 $1, Z2, Y6
	VEXTRACTI64X4 $1, Z3, Y7
	VPHADDD Y4, Y0, Y0
	VPHADDD Y5, Y1, Y1
	VPHADDD Y6, Y2, Y2
	VPHADDD Y7, Y3, Y3
	VPHADDD Y1, Y0, Y0
	VPHADDD Y3, Y2, Y2
	VEXTRACTI128 $1, Y0, X1
	VEXTRACTI128 $1, Y2, X3
	VPADDD X1, X0, X0
	VPADDD X3, X2, X2
	VPADDD (DX), X0, X0
	VPADDD 16(DX), X2, X2
	VPSRAD $7, X0, X0
	VPSRAD $7, X2, X2
	VPACKSSDW X2, X0, X0
	VPACKUSWB X0, X0, X0
	MOVL $127, AX
	VMOVD AX, X1
	VPBROADCASTB X1, X1
	VPMINUB X1, X0, X0
	VMOVQ X0, (R9)
	VZEROUPPER
	RET

// Fuse each block's two 16-lane activations with its eight L1 dot products.
// ACTIVATE squares clamped values in [0,255] and shifts the uint16 result
// to [0,127]. L1_DOT therefore has exact int16 pairs in [-32512,32258]
// even with the full int8 weight range. After widening, the full dot plus
// bias has magnitude at most 4096*127*128 + (1<<23), within signed int32.
TEXT ·ngnn7CompactL1AVX2(SB), NOSPLIT, $0-48
	MOVQ us+0(FP), DI
	MOVQ them+8(FP), R8
	MOVQ width+16(FP), CX
	MOVQ weights+24(FP), SI
	MOVQ bias+32(FP), DX
	MOVQ a1+40(FP), R9
	MOVQ CX, R10
	VPXOR Y0, Y0, Y0
	MOVL $255, AX
	VMOVD AX, X1
	VPBROADCASTW X1, Y1
	MOVL $1, AX
	VMOVD AX, X10
	VPBROADCASTW X10, Y10
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	VPXOR Y4, Y4, Y4
	VPXOR Y5, Y5, Y5
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPXOR Y12, Y12, Y12
	VPXOR Y13, Y13, Y13
	ANDQ $-32, CX
	JZ ngnn7_avx2_l1_switch

ngnn7_avx2_l1_block:
	ACTIVATE((DI), Y8)
	ACTIVATE(32(DI), Y11)
	ADDQ $64, DI
	SUBQ $32, CX

ngnn7_avx2_l1_dot:
	VPACKUSWB Y11, Y8, Y8
	VPERMQ $0xd8, Y8, Y8
	L1_DOT(0, Y2)
	L1_DOT(32, Y3)
	L1_DOT(64, Y4)
	L1_DOT(96, Y5)
	L1_DOT(128, Y6)
	L1_DOT(160, Y7)
	L1_DOT(192, Y12)
	L1_DOT(224, Y13)
	// Keep the flags from SUBQ until the branch.
	LEAQ 256(SI), SI
	JNZ ngnn7_avx2_l1_block

ngnn7_avx2_l1_switch:
	TESTQ R8, R8
	JZ ngnn7_avx2_l1_reduce
	MOVQ R10, CX
	TESTQ $16, CX
	JNZ ngnn7_avx2_l1_join
	MOVQ R8, DI
	XORQ R8, R8
	JMP ngnn7_avx2_l1_block

ngnn7_avx2_l1_join:
	// The weight layout sees the remaining 16 us lanes and the first
	// 16 them lanes as one block. The rest of them is block aligned.
	ACTIVATE((DI), Y8)
	ACTIVATE((R8), Y11)
	LEAQ 32(R8), DI
	XORQ R8, R8
	SUBQ $16, CX
	JMP ngnn7_avx2_l1_dot

ngnn7_avx2_l1_reduce:
	VPHADDD Y3, Y2, Y2
	VPHADDD Y5, Y4, Y4
	VPHADDD Y7, Y6, Y6
	VPHADDD Y13, Y12, Y12
	VPHADDD Y4, Y2, Y2
	VPHADDD Y12, Y6, Y6
	VEXTRACTI128 $1, Y2, X3
	VEXTRACTI128 $1, Y6, X7
	VPADDD X3, X2, X2
	VPADDD X7, X6, X6
	VPADDD (DX), X2, X2
	VPADDD 16(DX), X6, X6
	VPSRAD $7, X2, X2
	VPSRAD $7, X6, X6
	VPACKSSDW X6, X2, X2
	VPACKUSWB X2, X2, X2
	MOVL $127, AX
	VMOVD AX, X3
	VPBROADCASTB X3, X3
	VPMINUB X3, X2, X2
	VMOVQ X2, (R9)
	VZEROUPPER
	RET
