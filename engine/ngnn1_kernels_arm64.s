//go:build arm64 && !purego && !race

#include "textflag.h"

// ARMv8-A Advanced SIMD kernels for NGN's signed-int16 feature rows.
// Widths are validated by the NNUE loader: positive multiples of 16.

TEXT ·ngnn1AddRow(SB), NOSPLIT, $0-48
	MOVD acc_base+0(FP), R0
	MOVD row_base+24(FP), R1
	MOVD row_len+32(FP), R2
ngnn1AddRowLoop:
	VLD1 (R0), [V0.S4]
	VLD1.P 8(R1), [V1.H4]
	WORD $0x0f10a422 // SSHLL V2.4S, V1.4H, #0
	VADD V2.S4, V0.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB $4, R2
	CBNZ R2, ngnn1AddRowLoop
	RET

TEXT ·ngnn1SubRow(SB), NOSPLIT, $0-48
	MOVD acc_base+0(FP), R0
	MOVD row_base+24(FP), R1
	MOVD row_len+32(FP), R2
ngnn1SubRowLoop:
	VLD1 (R0), [V0.S4]
	VLD1.P 8(R1), [V1.H4]
	WORD $0x0f10a422 // SSHLL V2.4S, V1.4H, #0
	VSUB V2.S4, V0.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB $4, R2
	CBNZ R2, ngnn1SubRowLoop
	RET

TEXT ·ngnn1MoveRows(SB), NOSPLIT, $0-96
	MOVD dst_base+0(FP), R0
	MOVD src_base+24(FP), R1
	MOVD remove_base+48(FP), R2
	MOVD add_base+72(FP), R3
	MOVD add_len+80(FP), R4
ngnn1MoveRowsLoop:
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 8(R2), [V1.H4]
	VLD1.P 8(R3), [V2.H4]
	WORD $0x0f10a423 // SSHLL V3.4S, V1.4H, #0
	VSUB V3.S4, V0.S4, V0.S4
	WORD $0x0f10a444 // SSHLL V4.4S, V2.4H, #0
	VADD V4.S4, V0.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB $4, R4
	CBNZ R4, ngnn1MoveRowsLoop
	RET

TEXT ·ngnn1CaptureRows(SB), NOSPLIT, $0-120
	MOVD dst_base+0(FP), R0
	MOVD src_base+24(FP), R1
	MOVD remove_base+48(FP), R2
	MOVD capture_base+72(FP), R3
	MOVD add_base+96(FP), R4
	MOVD add_len+104(FP), R5
ngnn1CaptureRowsLoop:
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 8(R2), [V1.H4]
	VLD1.P 8(R3), [V2.H4]
	VLD1.P 8(R4), [V3.H4]
	WORD $0x0f10a424 // SSHLL V4.4S, V1.4H, #0
	VSUB V4.S4, V0.S4, V0.S4
	WORD $0x0f10a445 // SSHLL V5.4S, V2.4H, #0
	VSUB V5.S4, V0.S4, V0.S4
	WORD $0x0f10a466 // SSHLL V6.4S, V3.4H, #0
	VADD V6.S4, V0.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB $4, R5
	CBNZ R5, ngnn1CaptureRowsLoop
	RET

TEXT ·ngnn1CastleRows(SB), NOSPLIT, $0-144
	MOVD dst_base+0(FP), R0
	MOVD src_base+24(FP), R1
	MOVD removeKing_base+48(FP), R2
	MOVD removeRook_base+72(FP), R3
	MOVD addKing_base+96(FP), R4
	MOVD addRook_base+120(FP), R5
	MOVD addRook_len+128(FP), R6
ngnn1CastleRowsLoop:
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 8(R2), [V1.H4]
	VLD1.P 8(R3), [V2.H4]
	VLD1.P 8(R4), [V3.H4]
	VLD1.P 8(R5), [V4.H4]
	WORD $0x0f10a425 // SSHLL V5.4S, V1.4H, #0
	VSUB V5.S4, V0.S4, V0.S4
	WORD $0x0f10a446 // SSHLL V6.4S, V2.4H, #0
	VSUB V6.S4, V0.S4, V0.S4
	WORD $0x0f10a467 // SSHLL V7.4S, V3.4H, #0
	VADD V7.S4, V0.S4, V0.S4
	WORD $0x0f10a488 // SSHLL V8.4S, V4.4H, #0
	VADD V8.S4, V0.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB $4, R6
	CBNZ R6, ngnn1CastleRowsLoop
	RET

// Exact wide-weight dot product. Clamp acc to [0,255], square and multiply
// signed int16 weights in int32 lanes, then widen to int64 before accumulation.
TEXT ·ngnn1Dot(SB), NOSPLIT, $0-56
	MOVD acc_base+0(FP), R0
	MOVD weights_base+24(FP), R1
	MOVD weights_len+32(FP), R2
	LSR $2, R2, R2
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V5.B16, V5.B16, V5.B16
	MOVD $255, R7
	VMOV R7, V6.S[0]
	VDUP V6.S[0], V6.S4
ngnn1DotLoop:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 8(R1), [V1.H4]
	WORD $0x4ea56400 // SMAX V0.4S, V0.4S, V5.4S
	WORD $0x4ea66c00 // SMIN V0.4S, V0.4S, V6.4S
	WORD $0x4ea09c00 // MUL V0.4S, V0.4S, V0.4S
	WORD $0x0f10a422 // SSHLL V2.4S, V1.4H, #0
	WORD $0x4ea29c00 // MUL V0.4S, V0.4S, V2.4S
	WORD $0x0f20a403 // SSHLL V3.2D, V0.2S, #0
	WORD $0x4f20a404 // SSHLL2 V4.2D, V0.4S, #0
	VADD V3.D2, V8.D2, V8.D2
	VADD V4.D2, V9.D2, V9.D2
	SUB $1, R2
	CBNZ R2, ngnn1DotLoop
	WORD $0x4ee98508 // ADD V8.2D, V8.2D, V9.2D
	WORD $0x4ee8bd08 // ADDP V8.2D, V8.2D, V8.2D
	WORD $0x4e083d00 // UMOV R0, V8.D[0]
	MOVD R0, ret+48(FP)
	RET
