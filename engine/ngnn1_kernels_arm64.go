//go:build arm64 && !purego && !race

package engine

// ngnn1KernelBackend identifies the AArch64 Advanced SIMD implementation.
const ngnn1KernelBackend = "neon"

// The row and dot kernels use ARMv8-A Advanced SIMD, which is mandatory on
// AArch64. No ARMv8.2 DotProd instructions are required by NGN's int16 NNUE.
//
//go:noescape
func ngnn1AddRow(acc []int32, row []int16)

//go:noescape
func ngnn1SubRow(acc []int32, row []int16)

//go:noescape
func ngnn1MoveRows(dst, src []int32, remove, add []int16)

//go:noescape
func ngnn1CaptureRows(dst, src []int32, remove, capture, add []int16)

//go:noescape
func ngnn1CastleRows(dst, src []int32, removeKing, removeRook, addKing, addRook []int16)

//go:noescape
func ngnn1Dot(acc []int32, weights []int16) int64

func ngnn1MovePair(dst, src []int32, removeUs, addUs, removeThem, addThem []int16) {
	h := len(addUs)
	ngnn1MoveRows(dst[:h], src[:h], removeUs, addUs)
	ngnn1MoveRows(dst[h:], src[h:], removeThem, addThem)
}

func ngnn1CapturePair(dst, src []int32, removeUs, captureUs, addUs, removeThem, captureThem, addThem []int16) {
	h := len(addUs)
	ngnn1CaptureRows(dst[:h], src[:h], removeUs, captureUs, addUs)
	ngnn1CaptureRows(dst[h:], src[h:], removeThem, captureThem, addThem)
}

func ngnn1OutputSmall(us, them []int32, weights []int16) int64 {
	h := len(us)
	return ngnn1Dot(us, weights[:h]) + ngnn1Dot(them, weights[h:])
}
