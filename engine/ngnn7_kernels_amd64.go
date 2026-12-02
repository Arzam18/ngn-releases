//go:build amd64 && !purego && !race

package engine

// The existing v3 kernels use the Go runtime's mandatory AVX2 startup check.
// Lower GOAMD64 levels admit both AVX2 and pre-AVX2 CPUs.
var ngnn7HasAVX2 = ngnn1KernelBackend == "avx2" || ngnn7CPUAVX2()

func ngnn7CPUAVX2() bool

// The compact kernels already check AVX-512F/BW, OS support and NGN_FORCE_AVX2.
var ngnn7UseAVX512VNNI = ngnn16UseAVX512 && ngnn7HasAVX512VNNI()

func ngnn7HasAVX512VNNI() bool

//go:noescape
func ngnn7CompactL1AVX512(us, them *int16, width int, weights *int8, bias *[ngnn7L1]int32, a1 *[ngnn7L1]byte)

//go:noescape
func ngnn7CompactL1AVX2(us, them *int16, width int, weights *int8, bias *[ngnn7L1]int32, a1 *[ngnn7L1]byte)

//go:noescape
func ngnn7ActivateAVX2(dst *byte, accum *int16, width int)

//go:noescape
func ngnn7L1AVX2(inputs *byte, weights *int8, width int, sums *[ngnn7L1]int32)

//go:noescape
func ngnn7L2OutputAVX2(a1 *[ngnn7L1]byte, weights *[ngnn7L2 * ngnn7L1]int8, bias *[ngnn7L2]int32, output *[ngnn7L2]int8) int32

func (head *ngnn7Head) evaluateAVX2(inputs []byte) int {
	var sums [ngnn7L1]int32
	ngnn7L1AVX2(&inputs[0], &head.l1[0], len(inputs), &sums)
	var a1 [ngnn7L1]byte
	for i, sum := range sums {
		a1[i] = ngnn7Clip(sum + head.l1Bias[i])
	}
	return head.evaluateOutputAVX2(&a1)
}

func (head *ngnn7Head) evaluateOutputAVX2(a1 *[ngnn7L1]byte) int {
	return ngnn7Score(ngnn7L2OutputAVX2(a1, &head.l2, &head.l2Bias, &head.output) + head.outputBias)
}

func ngnn7EvaluateCompact(head *ngnn7Head, us, them []int16) int {
	h := len(us)
	// The AVX-512 kernel takes complete blocks from each perspective.
	if ngnn7UseAVX512VNNI && h%ngnn7Block == 0 {
		var a1 [ngnn7L1]byte
		ngnn7CompactL1AVX512(&us[0], &them[0], h, &head.l1[0], &head.l1Bias, &a1)
		return head.evaluateOutputAVX2(&a1)
	}
	if ngnn7HasAVX2 {
		var a1 [ngnn7L1]byte
		ngnn7CompactL1AVX2(&us[0], &them[0], h, &head.l1[0], &head.l1Bias, &a1)
		return head.evaluateOutputAVX2(&a1)
	}
	return ngnn7EvaluateCompactGo(head, us, them)
}
