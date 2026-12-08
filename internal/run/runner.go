package run

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"llm-eval/internal/config"
	"llm-eval/internal/dataset"
	"llm-eval/internal/grader"
	"llm-eval/internal/provider"
	"llm-eval/internal/report"
	"llm-eval/internal/state"
)

// ServerRunner binds one inference endpoint to a pool of workers.
type ServerRunner struct {
	Name     string
	Provider provider.ChatProvider
	Threads  int
}

// Runner drives concurrent evaluation across its servers.
type Runner struct {
	Servers    []ServerRunner
	Model      string
	Sampling   config.SamplingConfig
	Retries    int
	RetryDelay time.Duration
	Grader     grader.Grader
	Verbose    bool
	Agentic    AgenticConfig
}

type taskResult struct {
	Case      *state.Case
	Duration  float64
	Cancelled bool
}

// Evaluate runs every pending task to completion, accumulating results in st.
// Workers from each server compete for tasks from a shared queue; a task goes
// to whichever server's worker takes it.
func (r *Runner) Evaluate(ctx context.Context, st *state.State, ds dataset.Dataset, isCode bool) error {
	datasetType := ds.Type()

	// Reachability probe per server (advisory; the chat endpoint is what matters).
	for _, sr := range r.Servers {
		models, err := sr.Provider.ListModels(ctx)
		label := "(none)"
		if err == nil && len(models) > 0 {
			label = strings.Join(models, ", ")
		} else if err != nil {
			label = fmt.Sprintf("(unreachable: %v)", err)
		}
		fmt.Printf("  server %-24s [%s]\n", sr.Name, label)
	}

	pending := st.Pending()
	if len(pending) == 0 {
		fmt.Println("No pending tasks; nothing to do.")
		for _, line := range report.Summary(st) {
			fmt.Println(line)
		}
		return nil
	}

	total := len(pending)
	fmt.Printf("Processing %d %s task(s) across %d server(s)...\n", total, strings.ToUpper(datasetType), len(r.Servers))

	taskCh := make(chan state.TaskRef, total)
	for _, t := range pending {
		taskCh <- t
	}
	close(taskCh)

	// Agentic suites resolve their toolchains serially once per language
	// before workers start, so parallel episodes never race into the cache.
	var agentics *agenticRun
	if ad, ok := ds.(dataset.AgenticDataset); ok {
		agentics = r.prepareAgentic(ad)
	}

	resCh := make(chan taskResult, total)
	var wg sync.WaitGroup
	for _, sr := range r.Servers {
		for w := 0; w < sr.Threads; w++ {
			wg.Add(1)
			go func(sr ServerRunner) {
				defer wg.Done()
				for task := range taskCh {
					if ctx.Err() != nil {
						resCh <- taskResult{Cancelled: true}
						continue
					}
					start := time.Now()
					c := r.processTask(ctx, sr, ds, task, agentics)
					dur := time.Since(start).Seconds()
					if c == nil {
						resCh <- taskResult{Cancelled: true}
						continue
					}
					resCh <- taskResult{Case: c, Duration: dur}
				}
			}(sr)
		}
	}
	go func() { wg.Wait(); close(resCh) }()

	// Memoized filler so repeated dumps do not re-derive every prompt.
	var memoMu sync.Mutex
	memo := map[int][3]string{}
	fill := func(problemIdx int) (prompt, expected, questionText string) {
		memoMu.Lock()
		defer memoMu.Unlock()
		if v, ok := memo[problemIdx]; ok {
			return v[0], v[1], v[2]
		}
		p := ds.PromptAt(problemIdx)
		e := ds.ExpectedAt(problemIdx)
		q := ds.QuestionTextAt(problemIdx)
		memo[problemIdx] = [3]string{p, e, q}
		return p, e, q
	}

	nCorrect := 0
	processed := 0
	for tr := range resCh {
		if tr.Cancelled || ctx.Err() != nil {
			break
		}
		processed++
		st.AddResult(tr.Case)
		st.AddTime(tr.Duration)
		if tr.Case.Correct {
			nCorrect++
		}
		fmt.Println(report.ProgressLine(tr.Case, datasetType, isCode, processed, total, nCorrect))
		if r.Verbose {
			printVerbose(tr.Case)
		}
		if err := st.DumpJSON(fill); err != nil {
			fmt.Printf("warning: state dump failed: %v\n", err)
		}
	}

	for _, line := range report.Summary(st) {
		fmt.Println(line)
	}
	if err := st.DumpJSON(fill); err != nil {
		return fmt.Errorf("final state dump: %w", err)
	}
	return nil
}

// processTask drives one task: request, then grade. It returns nil when the run
// was cancelled.
func (r *Runner) processTask(ctx context.Context, sr ServerRunner, ds dataset.Dataset, task state.TaskRef, ag *agenticRun) *state.Case {
	if ag != nil {
		ad, _ := ds.(dataset.AgenticDataset)
		return r.processAgenticTask(ctx, sr, ad, task, ag)
	}
	prompt := ds.PromptAt(task.ProblemIdx)
	expected := ds.ExpectedAt(task.ProblemIdx)
	qtext := ds.QuestionTextAt(task.ProblemIdx)

	req := provider.ChatRequest{
		Model:    r.modelOrDefault(),
		Messages: []provider.Message{{Role: provider.RoleUser, Content: prompt}},
		Sampling: r.Sampling,
	}

	completion, err := provider.CompleteWithRetry(ctx, sr.Provider, req, r.Retries, r.RetryDelay)
	if err != nil {
		if ctx.Err() != nil {
			return nil
		}
		return &state.Case{
			TaskID:       task.TaskID,
			Prompt:       prompt,
			Expected:     expected,
			QuestionText: qtext,
			ServerName:   sr.Name,
			ChunkIdx:     task.ChunkIdx,
			ProblemIdx:   task.ProblemIdx,
			Status:       state.StatusServerError,
			GraderLog:    map[string]any{"error": err.Error()},
		}
	}

	if completion.FinishReason != "stop" {
		return &state.Case{
			TaskID:       task.TaskID,
			Prompt:       prompt,
			Expected:     expected,
			QuestionText: qtext,
			Response:     completion.Content,
			Reasoning:    completion.Reasoning,
			ServerName:   sr.Name,
			ChunkIdx:     task.ChunkIdx,
			ProblemIdx:   task.ProblemIdx,
			Status:       fmt.Sprintf("error: finish_reason=%s", completion.FinishReason),
			GraderLog:    map[string]any{"finish_reason": completion.FinishReason},
			Tokens:       intPtr(completion.Usage.CompletionTokens),
		}
	}

	gradedText := completion.Content
	if r.Grader.Type() != "exec" {
		gradedText = truncateLastLines(completion.Content, 10)
	}
	res := r.Grader.Grade(expected, gradedText)

	c := &state.Case{
		TaskID:       task.TaskID,
		Prompt:       prompt,
		Expected:     expected,
		QuestionText: qtext,
		Response:     completion.Content,
		Answer:       res.Answer,
		Correct:      res.Correct,
		Status:       state.StatusOK,
		GraderLog:    buildGraderLog(r.Grader, gradedText, res.Detail),
		Reasoning:    completion.Reasoning,
		ServerName:   sr.Name,
		ChunkIdx:     task.ChunkIdx,
		ProblemIdx:   task.ProblemIdx,
		Tokens:       intPtr(completion.Usage.CompletionTokens),
	}
	if completion.HasTimings {
		c.TPSGen = floatPtr(completion.Timings.PredictedPerSecond)
		c.TGenMS = floatPtr(completion.Timings.PredictedMS)
	}
	return c
}

func (r *Runner) modelOrDefault() string {
	if r.Model != "" {
		return r.Model
	}
	return "llama"
}

func buildGraderLog(g grader.Grader, gradedText string, detail map[string]any) map[string]any {
	log := map[string]any{"pred": gradedText, "grader_type": g.Type()}
	if pp, ok := g.(grader.Patterned); ok && pp.Pattern() != "" {
		log["pattern"] = pp.Pattern()
	}
	for k, v := range detail {
		log[k] = v
	}
	return log
}

// truncateLastLines keeps only the final n lines, so grading favors the answer
// a model lands on at the end of its reasoning.
func truncateLastLines(s string, n int) string {
	lines := strings.Split(s, "\n")
	if len(lines) <= n {
		return s
	}
	return strings.Join(lines[len(lines)-n:], "\n")
}

func printVerbose(c *state.Case) {
	fmt.Printf("\nCase %s: correct=%v\n", c.TaskID, c.Correct)
	fmt.Printf("  Expected: %s\n", c.Expected)
	if c.Response != "" {
		fmt.Printf("  Response: %s\n", truncateLastLines(c.Response, 20))
	}
	if c.Answer != "" {
		fmt.Printf("  Answer: %s\n", c.Answer)
	}
	fmt.Printf("  Status: %s\n", c.Status)
}

func intPtr(v int) *int           { return &v }
func floatPtr(v float64) *float64 { return &v }
