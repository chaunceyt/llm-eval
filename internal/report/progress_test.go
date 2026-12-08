package report

import (
	"math"
	"testing"
)

func almost(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func TestPassAtKEstimator(t *testing.T) {
	cases := []struct {
		n, c, k int
		want    float64
	}{
		{10, 0, 1, 0},
		{10, 1, 1, 0.1}, // c/n
		{10, 0, 10, 0},
		{10, 9, 10, 1},
		{5, 2, 3, 0.9}, // 1 - C(3,3)/C(5,3)
		{4, 1, 2, 0.5}, // 1 - C(3,2)/C(4,2)
		{6, 3, 2, 0.8}, // 1 - C(3,2)/C(6,2)
		{6, 2, 2, 0.6}, // 1 - C(4,2)/C(6,2)
	}
	for _, tc := range cases {
		if got := passAtK(tc.n, tc.c, tc.k); !almost(got, tc.want) {
			t.Errorf("passAtK(%d,%d,%d) = %v, want %v", tc.n, tc.c, tc.k, got, tc.want)
		}
	}
}

func TestWilsonInterval(t *testing.T) {
	lo, hi := wilson(0, 0)
	if !almost(lo, 0) || !almost(hi, 1) {
		t.Errorf("wilson(0,0) = [%v,%v], want [0,1]", lo, hi)
	}

	lo, hi = wilson(3, 5)
	if !(lo < 0.6 && hi > 0.6) {
		t.Errorf("wilson(3,5) = [%v,%v] does not bracket 0.6", lo, hi)
	}
	if lo < 0.2 || lo > 0.3 || hi < 0.8 || hi > 0.9 {
		t.Errorf("wilson(3,5) = [%v,%v] outside expected range", lo, hi)
	}

	lo, hi = wilson(10, 10)
	if lo < 0.7 {
		t.Errorf("wilson(10,10) lower %v below expected 0.7", lo)
	}
	if hi > 1.0001 {
		t.Errorf("wilson(10,10) upper %v above 1 (beyond float slack)", hi)
	}
}
