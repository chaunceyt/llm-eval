// Package run drives the evaluation: task setup, concurrent per-server workers,
// per-case processing, and result accumulation. It wires together the dataset,
// providers, grader, and state.
package run

import (
	"fmt"
	"math/rand"

	"llm-eval/internal/state"
)

// SetupTasks builds the shuffled, chunked task plan. Each chunk is a full
// re-shuffle of the suite, so requesting nCases at a multiple of the dataset
// size yields that many samples per problem.
func SetupTasks(datasetType string, datasetSize, nCases int, seed int64) []state.TaskRef {
	if datasetSize <= 0 {
		return nil
	}
	if nCases <= 0 {
		nCases = datasetSize
	}
	rng := rand.New(rand.NewSource(seed))
	chunks := (nCases + datasetSize - 1) / datasetSize

	var tasks []state.TaskRef
	for chunk := 0; chunk < chunks; chunk++ {
		remaining := nCases - chunk*datasetSize
		chunkSize := remaining
		if chunkSize > datasetSize {
			chunkSize = datasetSize
		}
		indices := make([]int, datasetSize)
		for i := range indices {
			indices[i] = i
		}
		rng.Shuffle(len(indices), func(a, b int) { indices[a], indices[b] = indices[b], indices[a] })
		for _, idx := range indices[:chunkSize] {
			taskID := fmt.Sprintf("%s_%03d_%03d", datasetType, chunk, idx)
			tasks = append(tasks, state.TaskRef{ProblemIdx: idx, ChunkIdx: chunk, TaskID: taskID})
		}
	}
	return tasks
}
