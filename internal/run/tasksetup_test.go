package run

import (
	"fmt"
	"reflect"
	"sort"
	"testing"
)

func TestSetupTasksCoversEachProblemOnce(t *testing.T) {
	tasks := SetupTasks("aime", 10, 10, 42)
	if len(tasks) != 10 {
		t.Fatalf("got %d tasks, want 10", len(tasks))
	}
	seen := map[int]int{}
	for _, tk := range tasks {
		seen[tk.ProblemIdx]++
		if tk.ChunkIdx != 0 {
			t.Fatalf("problem %d in chunk %d, want chunk 0", tk.ProblemIdx, tk.ChunkIdx)
		}
		want := fmt.Sprintf("aime_000_%03d", tk.ProblemIdx)
		if tk.TaskID != want {
			t.Fatalf("task id %q, want %q", tk.TaskID, want)
		}
	}
	idxs := make([]int, 0, 10)
	for i := range seen {
		idxs = append(idxs, i)
	}
	sort.Ints(idxs)
	want := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	if !reflect.DeepEqual(idxs, want) {
		t.Fatalf("problem coverage %v, want %v", idxs, want)
	}
	for _, n := range seen {
		if n != 1 {
			t.Fatalf("some problem appears %d times, want exactly once", n)
		}
	}
}

func TestSetupTasksMultiChunkSamplesEachProblem(t *testing.T) {
	tasks := SetupTasks("aime", 5, 10, 7)
	if len(tasks) != 10 {
		t.Fatalf("got %d tasks, want 10", len(tasks))
	}
	per := map[int]map[int]int{}
	for _, tk := range tasks {
		ch := per[tk.ProblemIdx]
		if ch == nil {
			ch = map[int]int{}
			per[tk.ProblemIdx] = ch
		}
		ch[tk.ChunkIdx]++
	}
	if len(per) != 5 {
		t.Fatalf("got %d distinct problems, want 5", len(per))
	}
	for p, ch := range per {
		if len(ch) != 2 {
			t.Fatalf("problem %d appears in chunks %v, want chunks 0 and 1", p, ch)
		}
		for c, n := range ch {
			if n != 1 {
				t.Fatalf("problem %d appears %d times in chunk %d, want once", p, n, c)
			}
		}
	}
}

func TestSetupTasksPartialChunk(t *testing.T) {
	tasks := SetupTasks("aime", 10, 4, 1)
	if len(tasks) != 4 {
		t.Fatalf("got %d tasks, want 4", len(tasks))
	}
	seen := map[int]bool{}
	for _, tk := range tasks {
		if seen[tk.ProblemIdx] {
			t.Fatalf("problem %d repeated within one chunk", tk.ProblemIdx)
		}
		seen[tk.ProblemIdx] = true
	}
}

func TestSetupTasksSeededDeterministic(t *testing.T) {
	a := SetupTasks("aime", 10, 20, 99)
	b := SetupTasks("aime", 10, 20, 99)
	c := SetupTasks("aime", 10, 20, 100)
	var la, lb, lc []string
	for _, tk := range a {
		la = append(la, tk.TaskID)
	}
	for _, tk := range b {
		lb = append(lb, tk.TaskID)
	}
	for _, tk := range c {
		lc = append(lc, tk.TaskID)
	}
	if !reflect.DeepEqual(la, lb) {
		t.Fatal("same seed produced different task orders")
	}
	if reflect.DeepEqual(la, lc) {
		t.Fatal("different seeds produced identical task orders")
	}
}
