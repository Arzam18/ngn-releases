//go:build amd64 && !purego && !race

#include "textflag.h"

// Each half has a nonzero multiple of eight signed int32 accumulator lanes.
TEXT ·pairedActivateAVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ first+8(FP), SI
	MOVQ second+16(FP), DX
	MOVQ length+24(FP), CX
	VPXOR Y0, Y0, Y0
	MOVL $254, AX
	VMOVD AX, X1
	VPBROADCASTD X1, Y1
pair:
	VPMAXSD (SI), Y0, Y2
	VPMAXSD (DX), Y0, Y3
	VPMINSD Y1, Y2, Y2
	VPMINSD Y1, Y3, Y3
	VPMULLD Y3, Y2, Y2
	VPSRLD $9, Y2, Y2
	VEXTRACTI128 $1, Y2, X3
	VPACKUSDW X3, X2, X2
	VPACKUSWB X2, X2, X2
	VMOVQ X2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $8, DI
	SUBQ $8, CX
	JNZ pair
	VZEROUPPER
	RET

// Each product fits in an unsigned word (254 * 254). The logical shift
// interprets that exact word as unsigned before packing into bytes.
TEXT ·pairedActivateCompactAVX2(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ first+8(FP), SI
	MOVQ second+16(FP), DX
	MOVQ length+24(FP), CX
	VPXOR X0, X0, X0
	MOVL $254, AX
	VMOVD AX, X1
	VPBROADCASTW X1, Y1
	CMPQ CX, $16
	JLT compactTail
compactPair:
	VPMAXSW (SI), Y0, Y2
	VPMAXSW (DX), Y0, Y3
	VPMINSW Y1, Y2, Y2
	VPMINSW Y1, Y3, Y3
	VPMULLW Y3, Y2, Y2
	VPSRLW $9, Y2, Y2
	VEXTRACTI128 $1, Y2, X3
	VPACKUSWB X3, X2, X2
	VMOVDQU X2, (DI)
	ADDQ $32, SI
	ADDQ $32, DX
	ADDQ $16, DI
	SUBQ $16, CX
	CMPQ CX, $16
	JGE compactPair
compactTail:
	TESTQ CX, CX
	JZ compactDone
	VPMAXSW (SI), X0, X2
	VPMAXSW (DX), X0, X3
	VPMINSW X1, X2, X2
	VPMINSW X1, X3, X3
	VPMULLW X3, X2, X2
	VPSRLW $9, X2, X2
	VPACKUSWB X2, X2, X2
	VMOVQ X2, (DI)
compactDone:
	VZEROUPPER
	RET

// Activations <=127 and signed weights >=-128 keep VPMADDUBSW exact.
// At most 2048 products fit comfortably in int32 before adding the bias.
TEXT ·pairedDotAVX2(SB), NOSPLIT, $0-28
	MOVQ input+0(FP), DI
	MOVQ weight+8(FP), SI
	MOVQ stride+16(FP), CX
	VPXOR Y0, Y0, Y0
	MOVL $1, AX
	VMOVD AX, X1
	VPBROADCASTW X1, Y1
dot:
	VMOVDQU (DI), Y2
	VPMADDUBSW (SI), Y2, Y2
	VPMADDWD Y1, Y2, Y2
	VPADDD Y2, Y0, Y0
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $32, CX
	JNZ dot
	VEXTRACTI128 $1, Y0, X1
	VPADDD X1, X0, X0
	VPHADDD X0, X0, X0
	VPHADDD X0, X0, X0
	VMOVD X0, AX
	MOVL AX, ret+24(FP)
	VZEROUPPER
	RET
