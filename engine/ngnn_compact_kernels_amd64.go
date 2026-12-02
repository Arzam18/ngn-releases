//go:build amd64 && amd64.v3 && !purego && !race

package engine

import (
	"os"
	"unsafe"
)

// NGN_FORCE_AVX2=1 selects the AVX2 kernels for this process.
var ngnn16UseAVX512 = os.Getenv("NGN_FORCE_AVX2") != "1" && ngnn16HasAVX512()

var ngnn16UseAVX2Pairs = !ngnn16UseAVX512

func ngnn16HasAVX512() bool

//go:noescape
func ngnn16RefreshRowsAVX512(acc []int16, removed, added []*int16)

// Exact word arithmetic, including modular intermediate overflow. Each row
// has H elements, H is a positive multiple of 16. Source and destination
// either alias exactly or are disjoint; accesses may be unaligned.
//
//go:noescape
func ngnn16AddRow(acc, row []int16)

//go:noescape
func ngnn16SubRow(acc, row []int16)

//go:noescape
func ngnn16MoveRows(dst, src, remove, add []int16)

//go:noescape
func ngnn16MovePair(dst, src, removeUs, addUs, removeThem, addThem []int16)

//go:noescape
func ngnn16CapturePair(dst, src, removeUs, captureUs, addUs, removeThem, captureThem, addThem []int16)

// These entries use one common width (a positive multiple of 32) for all
// rows. Passing row addresses avoids copying unused slice lengths and caps.
func ngnn16MovePairAVX2(dst, src, removeUs, addUs, removeThem, addThem []int16) {
	ngnn16MovePairAVX2Rows(unsafe.SliceData(dst), unsafe.SliceData(src),
		unsafe.SliceData(removeUs), unsafe.SliceData(addUs),
		unsafe.SliceData(removeThem), unsafe.SliceData(addThem), len(addUs))
}

func ngnn16CapturePairAVX2(dst, src, removeUs, captureUs, addUs, removeThem, captureThem, addThem []int16) {
	ngnn16CapturePairAVX2Rows(unsafe.SliceData(dst), unsafe.SliceData(src),
		unsafe.SliceData(removeUs), unsafe.SliceData(captureUs), unsafe.SliceData(addUs),
		unsafe.SliceData(removeThem), unsafe.SliceData(captureThem), unsafe.SliceData(addThem), len(addUs))
}

//go:noescape
func ngnn16MovePairAVX2Rows(dst, src, removeUs, addUs, removeThem, addThem *int16, width int)

//go:noescape
func ngnn16CapturePairAVX2Rows(dst, src, removeUs, captureUs, addUs, removeThem, captureThem, addThem *int16, width int)

//go:noescape
func ngnn16CastleRows(dst, src, removeKing, removeRook, addKing, addRook []int16)

// Same loader-proved output[-128,128] and H<=2048 lane-sum bound as ngnn1OutputSmall.
//
//go:noescape
func ngnn16OutputSmall(us, them, weights []int16) int64
