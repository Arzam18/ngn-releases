//go:build arm64 && !purego && !race

package engine

import "unsafe"

// The compact int16 accumulator uses ARMv8-A NEON for row and dot kernels.
// AVX-512/AVX2-only accelerations remain disabled on ARM64 and keep their
// portable Go fallbacks. Arithmetic is exact modulo 2^16.
const ngnn16UseAVX512 = false
const ngnn16UseAVX2Pairs = false

// ngnn16RefreshRows applies each removed and added PP3Wide row using the
// NEON row kernels. The Go source supplies pointers to immutable network rows.
func ngnn16RefreshRows(acc []int16, removed, added []*int16) {
	for _, row := range removed {
		ngnn16SubRow(acc, unsafe.Slice(row, len(acc)))
	}
	for _, row := range added {
		ngnn16AddRow(acc, unsafe.Slice(row, len(acc)))
	}
}

//go:noescape
func ngnn16AddRow(acc, row []int16)

//go:noescape
func ngnn16SubRow(acc, row []int16)

//go:noescape
func ngnn16MoveRows(dst, src, remove, add []int16)

//go:noescape
func ngnn16Dot(acc, weights []int16) int64

func ngnn16MovePair(dst, src, removeUs, addUs, removeThem, addThem []int16) {
	h := len(addUs)
	ngnn16MoveRows(dst[:h], src[:h], removeUs, addUs)
	ngnn16MoveRows(dst[h:], src[h:], removeThem, addThem)
}

func ngnn16CapturePair(dst, src, removeUs, captureUs, addUs, removeThem, captureThem, addThem []int16) {
	h := len(addUs)
	for i := range addUs {
		dst[i] = src[i] - removeUs[i] - captureUs[i] + addUs[i]
		dst[h+i] = src[h+i] - removeThem[i] - captureThem[i] + addThem[i]
	}
}

// These wrappers are never selected because ngnn16UseAVX2Pairs is false.
// Keeping them defined preserves the shared compact evaluator call sites.
func ngnn16MovePairAVX2(dst, src, removeUs, addUs, removeThem, addThem []int16) {
	ngnn16MovePair(dst, src, removeUs, addUs, removeThem, addThem)
}

func ngnn16CapturePairAVX2(dst, src, removeUs, captureUs, addUs, removeThem, captureThem, addThem []int16) {
	ngnn16CapturePair(dst, src, removeUs, captureUs, addUs, removeThem, captureThem, addThem)
}

func ngnn16CastleRows(dst, src, removeKing, removeRook, addKing, addRook []int16) {
	for i := range addKing {
		dst[i] = src[i] - removeKing[i] - removeRook[i] + addKing[i] + addRook[i]
	}
}

func ngnn16OutputSmall(us, them, weights []int16) int64 {
	h := len(us)
	return ngnn16Dot(us, weights[:h]) + ngnn16Dot(them, weights[h:])
}

// The AVX-512 refresh implementation is not available on ARM64. The call is
// guarded by ngnn16UseAVX512=false; panic makes accidental selection explicit.
func ngnn16RefreshRowsAVX512(acc []int16, removed, added []*int16) {
	panic("AVX-512 refresh is unavailable on ARM64")
}
