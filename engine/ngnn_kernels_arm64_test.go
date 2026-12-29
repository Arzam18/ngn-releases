//go:build arm64 && !purego && !race

package engine

import (
	"math/rand"
	"strconv"
	"testing"
)

func TestNGNN1NEONKernelsMatchGo(t *testing.T) {
	rng := rand.New(rand.NewSource(0x4e474e))
	for _, width := range []int{16, 256, 768, 1280, 2048} {
		t.Run(strconv.Itoa(width), func(t *testing.T) {
			acc := make([]int32, width)
			row, remove, capture, add := make([]int16, width), make([]int16, width), make([]int16, width), make([]int16, width)
			for i := 0; i < width; i++ {
				acc[i] = int32(rng.Uint32())
				row[i] = int16(rng.Uint32())
				remove[i] = int16(rng.Uint32())
				capture[i] = int16(rng.Uint32())
				add[i] = int16(rng.Uint32())
			}

			got := append([]int32(nil), acc...)
			want := append([]int32(nil), acc...)
			ngnn1AddRow(got, row)
			ngnn1AddRowGo(want, row)
			assertInt32SliceEqual(t, "add row", got, want)

			got = append([]int32(nil), acc...)
			want = append([]int32(nil), acc...)
			ngnn1SubRow(got, row)
			ngnn1SubRowGo(want, row)
			assertInt32SliceEqual(t, "sub row", got, want)

			got = make([]int32, width)
			want = make([]int32, width)
			ngnn1MoveRows(got, acc, remove, add)
			ngnn1MoveRowsGo(want, acc, remove, add)
			assertInt32SliceEqual(t, "move rows", got, want)

			got = make([]int32, width)
			want = make([]int32, width)
			ngnn1CaptureRows(got, acc, remove, capture, add)
			ngnn1CaptureRowsGo(want, acc, remove, capture, add)
			assertInt32SliceEqual(t, "capture rows", got, want)

			got = make([]int32, width)
			want = make([]int32, width)
			ngnn1CastleRows(got, acc, remove, capture, row, add)
			ngnn1CastleRowsGo(want, acc, remove, capture, row, add)
			assertInt32SliceEqual(t, "castle rows", got, want)

			weights := make([]int16, width)
			for i := range weights {
				weights[i] = int16(rng.Uint32())
			}
			if got, want := ngnn1Dot(acc, weights), ngnn1DotGo(acc, weights); got != want {
				t.Fatalf("wide dot: got %d, want %d", got, want)
			}

			smallWeights := make([]int16, 2*width)
			for i := range smallWeights {
				smallWeights[i] = int16(rng.Intn(257) - 128)
			}
			gotSmall := ngnn1OutputSmall(acc, acc, smallWeights)
			wantSmall := ngnn1DotGo(acc, smallWeights[:width]) + ngnn1DotGo(acc, smallWeights[width:])
			if gotSmall != wantSmall {
				t.Fatalf("small output dot: got %d, want %d", gotSmall, wantSmall)
			}
		})
	}
}

func TestNGNN16NEONKernelsMatchGo(t *testing.T) {
	rng := rand.New(rand.NewSource(0x4e474e16))
	for _, width := range []int{16, 256, 768, 1280, 2048} {
		t.Run(strconv.Itoa(width), func(t *testing.T) {
			acc := make([]int16, width)
			row, remove, add, weights := make([]int16, width), make([]int16, width), make([]int16, width), make([]int16, width)
			for i := 0; i < width; i++ {
				acc[i] = int16(rng.Uint32())
				row[i] = int16(rng.Uint32())
				remove[i] = int16(rng.Uint32())
				add[i] = int16(rng.Uint32())
				weights[i] = int16(rng.Uint32())
			}

			got := append([]int16(nil), acc...)
			want := append([]int16(nil), acc...)
			ngnn16AddRow(got, row)
			for i := range want {
				want[i] += row[i]
			}
			assertInt16SliceEqual(t, "compact add row", got, want)

			got = append([]int16(nil), acc...)
			want = append([]int16(nil), acc...)
			ngnn16SubRow(got, row)
			for i := range want {
				want[i] -= row[i]
			}
			assertInt16SliceEqual(t, "compact sub row", got, want)

			src := append([]int16(nil), acc...)
			got, want = make([]int16, width), make([]int16, width)
			ngnn16MoveRows(got, src, remove, add)
			for i := range want {
				want[i] = src[i] - remove[i] + add[i]
			}
			assertInt16SliceEqual(t, "compact move rows", got, want)

			if got, want := ngnn16Dot(acc, weights), compactDotGo(acc, weights); got != want {
				t.Fatalf("compact dot: got %d, want %d", got, want)
			}
		})
	}
}

func TestNGNN16NEONRefreshRowsMatchesGo(t *testing.T) {
	const width = 768
	rng := rand.New(rand.NewSource(0x4e474e1606))
	got := make([]int16, width)
	want := make([]int16, width)
	for i := range got {
		got[i] = int16(rng.Uint32())
		want[i] = got[i]
	}

	removedRows := make([][]int16, 7)
	addedRows := make([][]int16, 9)
	removed := make([]*int16, len(removedRows))
	added := make([]*int16, len(addedRows))
	for i := range removedRows {
		removedRows[i] = make([]int16, width)
		for j := range removedRows[i] {
			removedRows[i][j] = int16(rng.Uint32())
			want[j] -= removedRows[i][j]
		}
		removed[i] = &removedRows[i][0]
	}
	for i := range addedRows {
		addedRows[i] = make([]int16, width)
		for j := range addedRows[i] {
			addedRows[i][j] = int16(rng.Uint32())
			want[j] += addedRows[i][j]
		}
		added[i] = &addedRows[i][0]
	}

	ngnn16RefreshRows(got, removed, added)
	assertInt16SliceEqual(t, "compact batched refresh", got, want)
}

func TestNGNN16NEONDotClampBoundaries(t *testing.T) {
	acc := make([]int16, 16)
	weights := make([]int16, 16)
	accValues := [...]int16{-32768, -256, -1, 0, 1, 2, 127, 254, 255, 256, 257, 1024, 32767, -32767, 128, 250}
	weightValues := [...]int16{-32768, 32767, -1, 1, -32768, 32767, -12345, 23456, -32768, 32767, -1, 1, -32768, 32767, -30000, 30000}
	copy(acc, accValues[:])
	copy(weights, weightValues[:])

	if got, want := ngnn16Dot(acc, weights), compactDotGo(acc, weights); got != want {
		t.Fatalf("compact dot clamp boundaries: got %d, want %d", got, want)
	}
}

func compactDotGo(acc, weights []int16) int64 {
	var sum int64
	for i, value := range acc {
		x := int64(min(255, max(0, value)))
		sum += x * x * int64(weights[i])
	}
	return sum
}

func assertInt32SliceEqual(t *testing.T, label string, got, want []int32) {
	t.Helper()
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s lane %d: got %d, want %d", label, i, got[i], want[i])
		}
	}
}

func assertInt16SliceEqual(t *testing.T, label string, got, want []int16) {
	t.Helper()
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s lane %d: got %d, want %d", label, i, got[i], want[i])
		}
	}
}
