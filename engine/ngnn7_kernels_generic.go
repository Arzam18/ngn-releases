//go:build !amd64 || purego || race

package engine

const ngnn7HasAVX2 = false

func (head *ngnn7Head) evaluateAVX2(inputs []byte) int {
	return head.evaluateGo(inputs)
}

func ngnn7EvaluateCompact(head *ngnn7Head, us, them []int16) int {
	return ngnn7EvaluateCompactGo(head, us, them)
}
