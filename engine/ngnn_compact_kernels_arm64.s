//go:build arm64 && !purego && !race

#include "textflag.h"

// Compact int16 accumulator kernels. Operations intentionally wrap modulo
// 2^16, matching the Go reference implementation.

TEXT ·ngnn16AddRow(SB), NOSPLIT, $0-48
	MOVD acc_base+0(FP), R0
	MOVD row_base+24(FP), R1
	MOVD row_len+32(FP), R2
ngnn16AddRowLoop:
	VLD1 (R0), [V0.H8]
	VLD1.P 16(R1), [V1.H8]
	VADD V1.H8, V0.H8, V0.H8
	VST1.P [V0.H8], 16(R0)
	SUB $8, R2
	CBNZ R2, ngnn16AddRowLoop
	RET

TEXT ·ngnn16SubRow(SB), NOSPLIT, $0-48
	MOVD acc_base+0(FP), R0
	MOVD row_base+24(FP), R1
	MOVD row_len+32(FP), R2
ngnn16SubRowLoop:
	VLD1 (R0), [V0.H8]
	VLD1.P 16(R1), [V1.H8]
	VSUB V1.H8, V0.H8, V0.H8
	VST1.P [V0.H8], 16(R0)
	SUB $8, R2
	CBNZ R2, ngnn16SubRowLoop
	RET

TEXT ·ngnn16MoveRows(SB), NOSPLIT, $0-96
	MOVD dst_base+0(FP), R0
	MOVD src_base+24(FP), R1
	MOVD remove_base+48(FP), R2
	MOVD add_base+72(FP), R3
	MOVD add_len+80(FP), R4
ngnn16MoveRowsLoop:
	VLD1.P 16(R1), [V0.H8]
	VLD1.P 16(R2), [V1.H8]
	VLD1.P 16(R3), [V2.H8]
	VSUB V1.H8, V0.H8, V0.H8
	VADD V2.H8, V0.H8, V0.H8
	VST1.P [V0.H8], 16(R0)
	SUB $8, R4
	CBNZ R4, ngnn16MoveRowsLoop
	RET

// Clamped compact output path. The [0,255] activation is widened to int32,
// multiplied by itself and the signed weight, then accumulated in int64.
TEXT ·ngnn16Dot(SB), NOSPLIT, $0-56
	MOVD acc_base+0(FP), R0
	MOVD weights_base+24(FP), R1
	MOVD weights_len+32(FP), R2
	LSR $2, R2, R2
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V5.B16, V5.B16, V5.B16
	MOVD $255, R7
	VMOV R7, V6.H[0]
	VDUP V6.H[0], V6.H4
ngnn16DotLoop:
	VLD1.P 8(R0), [V0.H4]
	VLD1.P 8(R1), [V1.H4]
	WORD $0x0e656400 // SMAX V0.4H, V0.4H, V5.4H
	WORD $0x0e666c00 // SMIN V0.4H, V0.4H, V6.4H
	WORD $0x2f10a402 // USHLL V2.4S, V0.4H, #0
	WORD $0x0f10a423 // SSHLL V3.4S, V1.4H, #0
	WORD $0x4ea29c42 // MUL V2.4S, V2.4S, V2.4S
	WORD $0x4ea39c42 // MUL V2.4S, V2.4S, V3.4S (Vn=V2, Vm=V3)
	WORD $0x0f20a444 // SSHLL V4.2D, V2.2S, #0
	WORD $0x4f20a447 // SSHLL2 V7.2D, V2.4S, #0
	VADD V4.D2, V8.D2, V8.D2
	VADD V7.D2, V9.D2, V9.D2
	SUB $1, R2
	CBNZ R2, ngnn16DotLoop
	WORD $0x4ee98508 // ADD V8.2D, V8.2D, V9.2D
	WORD $0x4ee8bd08 // ADDP V8.2D, V8.2D, V8.2D
	WORD $0x4e083d00 // UMOV R0, V8.D[0]
	MOVD R0, ret+48(FP)
	RET
