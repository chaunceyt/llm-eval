// Package state accumulates evaluation results, supports resuming an
// interrupted run, and serializes the state for reporting. It is deliberately
// agnostic of datasets: the run loop populates cases through the Dataset
// surface and hands completed records in here.
package state

import (
	"encoding/json"
	"os"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// Case outcome statuses.
const (
	StatusOK          = "ok"
	StatusPending     = "pending"
	StatusServerError = "server_error"
)

// TaskRef pairs a problem index with its shuffled task id and chunk index.
type TaskRef struct {
	ProblemIdx int
	ChunkIdx   int
	TaskID     string
}

// Case is one task's accumulated record.
type Case struct {
	TaskID       string         `json:"task_id"`
	Prompt       string         `json:"prompt"`
	Expected     string         `json:"expected"`
	QuestionText string         `json:"question_text,omitempty"`
	Response     string         `json:"response"`
	Answer       string         `json:"answer"`
	GraderLog    map[string]any `json:"grader_log"`
	Correct      bool           `json:"correct"`
	Status       string         `json:"status"`
	Tokens       *int           `json:"tokens"`
	TPSGen       *float64       `json:"tps_gen"`
	TGenMS       *float64       `json:"t_gen_ms"`
	Reasoning    string         `json:"reasoning_content"`
	ServerName   string         `json:"server_name"`
	ChunkIdx     int            `json:"chunk_idx"`
	ProblemIdx   int            `json:"problem_idx"`
}

// State is the mutable, concurrency-safe accumulation of results.
type State struct {
	DatasetType    string
	ModelName      string
	SamplingConfig map[string]any
	OutputFile     string

	Tasks     []TaskRef
	Cases     map[string]*Case
	Total     int
	Correct   int
	TotalTime float64

	mu sync.Mutex
}

// New builds an empty state.
func New(datasetType, modelName, outputFile string, sampling map[string]any) *State {
	return &State{
		DatasetType:    datasetType,
		ModelName:      modelName,
		SamplingConfig: sampling,
		OutputFile:     outputFile,
		Cases:          map[string]*Case{},
	}
}

// SetTasks records the full task plan.
func (s *State) SetTasks(tasks []TaskRef) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Tasks = tasks
}

// AddResult records a completed task, replacing any prior record.
func (s *State) AddResult(c *Case) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.Cases[c.TaskID] = c
	s.Correct = countCorrect(s.Cases)
}

// AddTime accumulates wall-clock time spent.
func (s *State) AddTime(seconds float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.TotalTime += seconds
}

// Pending returns tasks whose record is not yet completed.
func (s *State) Pending() []TaskRef {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []TaskRef
	for _, t := range s.Tasks {
		if st := s.Cases[t.TaskID]; st == nil || st.Status != StatusOK {
			out = append(out, t)
		}
	}
	return out
}

// IsComplete reports whether every task has a completed record.
func (s *State) IsComplete() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.Tasks) == 0 {
		return false
	}
	for _, t := range s.Tasks {
		if st := s.Cases[t.TaskID]; st == nil || st.Status != StatusOK {
			return false
		}
	}
	return true
}

// Record returns the accumulated record for one task, or nil when absent.
func (s *State) Record(taskID string) *Case {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.Cases[taskID]
}

// CompletedCases returns the finished records.
func (s *State) CompletedCases() map[string]*Case {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := map[string]*Case{}
	for id, c := range s.Cases {
		if c.Status == StatusOK {
			out[id] = c
		}
	}
	return out
}

// ServerErrorCount reports how many records are server errors.
func (s *State) ServerErrorCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, c := range s.Cases {
		if c.Status == StatusServerError {
			n++
		}
	}
	return n
}

// AccuracyCI computes the interval over completed records.
func (s *State) AccuracyCI() (lower, upper float64) {
	completed := s.CompletedCases()
	correct := 0
	for _, c := range completed {
		if c.Correct {
			correct++
		}
	}
	return WilsonInterval(correct, len(completed))
}

// CaseFiller lazily supplies prompt/expected/question text for tasks that were
// never run, so pending entries can be fully populated at dump time.
type CaseFiller func(problemIdx int) (prompt, expected, questionText string)

type dumpTaskStates struct {
	Total     int              `json:"total"`
	Correct   int              `json:"correct"`
	TotalTime float64          `json:"total_time"`
	CILower   float64          `json:"ci_lower"`
	CIUpper   float64          `json:"ci_upper"`
	Cases     map[string]*Case `json:"cases"`
}

type dumpEnvelope struct {
	ID             string         `json:"id"`
	ModelName      string         `json:"model_name"`
	Tasks          []string       `json:"tasks"`
	TaskStates     dumpTaskStates `json:"task_states"`
	SamplingConfig map[string]any `json:"sampling_config"`
}

// DumpJSON writes the state file. Tasks lacking a record are emitted as pending
// entries, populated through fill when provided.
func (s *State) DumpJSON(fill CaseFiller) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	all := map[string]*Case{}
	var taskIDs []string
	for _, t := range s.Tasks {
		taskIDs = append(taskIDs, t.TaskID)
		if c, ok := s.Cases[t.TaskID]; ok {
			all[t.TaskID] = c
			continue
		}
		c := &Case{
			TaskID:     t.TaskID,
			Status:     StatusPending,
			ChunkIdx:   t.ChunkIdx,
			ProblemIdx: t.ProblemIdx,
			GraderLog:  map[string]any{},
		}
		if fill != nil {
			c.Prompt, c.Expected, c.QuestionText = fill(t.ProblemIdx)
		}
		all[t.TaskID] = c
	}
	// Preserve any records not in the current task plan (e.g. after a plan change).
	for id, c := range s.Cases {
		if _, ok := all[id]; !ok {
			all[id] = c
		}
	}
	// Orders tasks deterministically for stable dumps.
	sort.Slice(taskIDs, func(i, j int) bool { return taskIDs[i] < taskIDs[j] })

	ciLower, ciUpper := s.AccuracyCIUnlocked()
	env := dumpEnvelope{
		ID:        s.DatasetType,
		ModelName: s.ModelName,
		Tasks:     taskIDs,
		TaskStates: dumpTaskStates{
			Total:     len(s.Tasks),
			Correct:   s.Correct,
			TotalTime: s.TotalTime,
			CILower:   ciLower,
			CIUpper:   ciUpper,
			Cases:     all,
		},
		SamplingConfig: s.SamplingConfig,
	}
	raw, err := json.MarshalIndent(env, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(s.OutputFile, append(raw, '\n'), 0o644)
}

// AccuracyCIUnlocked computes the interval; caller must hold s.mu.
func (s *State) AccuracyCIUnlocked() (float64, float64) {
	correct := 0
	total := 0
	for _, c := range s.Cases {
		if c.Status == StatusOK {
			total++
			if c.Correct {
				correct++
			}
		}
	}
	return WilsonInterval(correct, total)
}

// Load reconstructs a state from a prior dump, for resuming.
func Load(path, datasetType, modelName string, sampling map[string]any) (*State, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var env dumpEnvelope
	if err := json.Unmarshal(raw, &env); err != nil {
		return nil, err
	}
	s := New(datasetType, modelName, path, sampling)
	s.Tasks = nil
	s.Cases = env.TaskStates.Cases
	if s.Cases == nil {
		s.Cases = map[string]*Case{}
	}
	s.Total = env.TaskStates.Total
	s.Correct = env.TaskStates.Correct
	s.TotalTime = env.TaskStates.TotalTime
	for _, tid := range env.Tasks {
		s.Tasks = append(s.Tasks, TaskRef{
			ProblemIdx: parseProblemIdx(tid),
			ChunkIdx:   parseChunkIdx(tid),
			TaskID:     tid,
		})
	}
	if env.ID != "" {
		s.DatasetType = env.ID
	}
	if env.ModelName != "" {
		s.ModelName = env.ModelName
	}
	if env.SamplingConfig != nil {
		s.SamplingConfig = env.SamplingConfig
	}
	return s, nil
}

func countCorrect(cases map[string]*Case) int {
	n := 0
	for _, c := range cases {
		if c.Status == StatusOK && c.Correct {
			n++
		}
	}
	return n
}

// parseChunkIdx extracts the chunk index from a task id of the form
// "{type}_{chunk:03d}_{problem:03d}".
func parseChunkIdx(taskID string) int {
	parts := strings.Split(taskID, "_")
	if len(parts) >= 3 {
		return atoi(parts[len(parts)-2])
	}
	return 0
}

// parseProblemIdx extracts the trailing problem index from a task id.
func parseProblemIdx(taskID string) int {
	parts := strings.Split(taskID, "_")
	if len(parts) >= 3 {
		return atoi(parts[len(parts)-1])
	}
	return 0
}

// atoi parses a non-negative integer, returning 0 on failure.
func atoi(s string) int {
	n, err := strconv.Atoi(s)
	if err != nil {
		return 0
	}
	return n
}
