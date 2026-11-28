//go:build arm64 && !purego && !race

package engine

// The compact accumulator keeps exact wrapping int16 arithmetic. Its row
// updates use NEON; unsupported compound shapes use the Go reference loops.
//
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

func ngnn16CastleRows(dst, src, removeKing, removeRook, addKing, addRook []int16) {
	for i := range addKing {
		dst[i] = src[i] - removeKing[i] - removeRook[i] + addKing[i] + addRook[i]
	}
}

func ngnn16OutputSmall(us, them, weights []int16) int64 {
	h := len(us)
	return ngnn16Dot(us, weights[:h]) + ngnn16Dot(them, weights[h:])
}
