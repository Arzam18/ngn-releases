//go:build !amd64 || purego || race

package engine

func pairedActivate(dst []byte, first, second []int32) {
	pairedActivateGo(dst, first, second)
}

func pairedActivateCompact(dst []byte, first, second []int16) {
	pairedActivateCompactGo(dst, first, second)
}

func pairedDot(input []byte, weight []int8) int32 {
	return pairedDotGo(input, weight)
}
