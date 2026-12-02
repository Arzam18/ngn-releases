//go:build amd64 && !purego && !race

package engine

//go:noescape
func pairedActivateAVX2(dst *byte, first, second *int32, length int)

//go:noescape
func pairedActivateCompactAVX2(dst *byte, first, second *int16, length int)

//go:noescape
func pairedDotAVX2(input *byte, weight *int8, stride int) int32

func pairedActivate(dst []byte, first, second []int32) {
	if ngnn7HasAVX2 {
		pairedActivateAVX2(&dst[0], &first[0], &second[0], len(dst))
		return
	}
	pairedActivateGo(dst, first, second)
}

func pairedActivateCompact(dst []byte, first, second []int16) {
	if ngnn7HasAVX2 {
		pairedActivateCompactAVX2(&dst[0], &first[0], &second[0], len(dst))
		return
	}
	pairedActivateCompactGo(dst, first, second)
}

func pairedDot(input []byte, weight []int8) int32 {
	if ngnn7HasAVX2 {
		return pairedDotAVX2(&input[0], &weight[0], len(input))
	}
	return pairedDotGo(input, weight)
}
