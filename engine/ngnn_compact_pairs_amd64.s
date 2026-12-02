//go:build amd64 && amd64.v3 && !purego && !race

#include "textflag.h"

// Each step updates two YMM vectors for both perspectives with wrapping
// word arithmetic. The four parent loads precede the stores for in-place use.
#define MOVE_PAIR_STEP \
	VMOVDQU (SI)(AX*1), Y0; \
	VMOVDQU (R13)(AX*1), Y1; \
	VMOVDQU 32(SI)(AX*1), Y2; \
	VMOVDQU 32(R13)(AX*1), Y3; \
	VPSUBW (R8)(AX*1), Y0, Y0; \
	VPSUBW (R10)(AX*1), Y1, Y1; \
	VPSUBW 32(R8)(AX*1), Y2, Y2; \
	VPSUBW 32(R10)(AX*1), Y3, Y3; \
	VPADDW (R9)(AX*1), Y0, Y0; \
	VPADDW (R11)(AX*1), Y1, Y1; \
	VPADDW 32(R9)(AX*1), Y2, Y2; \
	VPADDW 32(R11)(AX*1), Y3, Y3; \
	VMOVDQU Y0, (DI)(AX*1); \
	VMOVDQU Y1, (R12)(AX*1); \
	VMOVDQU Y2, 32(DI)(AX*1); \
	VMOVDQU Y3, 32(R12)(AX*1); \
	ADDQ $64, AX

TEXT ·ngnn16MovePairAVX2Rows(SB), NOSPLIT, $0-56
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ removeUs+16(FP), R8
	MOVQ addUs+24(FP), R9
	MOVQ removeThem+32(FP), R10
	MOVQ addThem+40(FP), R11
	MOVQ width+48(FP), CX
	LEAQ (DI)(CX*2), R12
	LEAQ (SI)(CX*2), R13
	ADDQ CX, CX
	XORL AX, AX
	TESTQ $64, CX
	JNE MovePairAVX2Half
	PCALIGN $32
MovePairAVX2Loop:
	MOVE_PAIR_STEP
MovePairAVX2Half:
	MOVE_PAIR_STEP
	CMPQ AX, CX
	JB MovePairAVX2Loop
	VZEROUPPER
	RET

#define CAPTURE_PAIR_STEP \
	VMOVDQU (SI)(AX*1), Y0; \
	VMOVDQU (DX)(AX*1), Y1; \
	VMOVDQU 32(SI)(AX*1), Y2; \
	VMOVDQU 32(DX)(AX*1), Y3; \
	VPSUBW (R8)(AX*1), Y0, Y0; \
	VPSUBW (R11)(AX*1), Y1, Y1; \
	VPSUBW 32(R8)(AX*1), Y2, Y2; \
	VPSUBW 32(R11)(AX*1), Y3, Y3; \
	VPSUBW (R9)(AX*1), Y0, Y0; \
	VPSUBW (R12)(AX*1), Y1, Y1; \
	VPSUBW 32(R9)(AX*1), Y2, Y2; \
	VPSUBW 32(R12)(AX*1), Y3, Y3; \
	VPADDW (R10)(AX*1), Y0, Y0; \
	VPADDW (R13)(AX*1), Y1, Y1; \
	VPADDW 32(R10)(AX*1), Y2, Y2; \
	VPADDW 32(R13)(AX*1), Y3, Y3; \
	VMOVDQU Y0, (DI)(AX*1); \
	VMOVDQU Y1, (BX)(AX*1); \
	VMOVDQU Y2, 32(DI)(AX*1); \
	VMOVDQU Y3, 32(BX)(AX*1); \
	ADDQ $64, AX

TEXT ·ngnn16CapturePairAVX2Rows(SB), NOSPLIT, $0-72
	MOVQ dst+0(FP), DI
	MOVQ src+8(FP), SI
	MOVQ removeUs+16(FP), R8
	MOVQ captureUs+24(FP), R9
	MOVQ addUs+32(FP), R10
	MOVQ removeThem+40(FP), R11
	MOVQ captureThem+48(FP), R12
	MOVQ addThem+56(FP), R13
	MOVQ width+64(FP), CX
	LEAQ (DI)(CX*2), BX
	LEAQ (SI)(CX*2), DX
	ADDQ CX, CX
	XORL AX, AX
	TESTQ $64, CX
	JNE CapturePairAVX2Half
	PCALIGN $32
CapturePairAVX2Loop:
	CAPTURE_PAIR_STEP
CapturePairAVX2Half:
	CAPTURE_PAIR_STEP
	CMPQ AX, CX
	JB CapturePairAVX2Loop
	VZEROUPPER
	RET
