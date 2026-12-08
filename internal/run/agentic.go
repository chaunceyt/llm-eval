package run

import (
	"context"
	"fmt"
	"os"
	"sort"
	"time"

	"llm-eval/internal/agentic"
	"llm-eval/internal/dataset"
	"llm-eval/internal/provider"
	"llm-eval/internal/state"
)

// AgenticConfig bounds agentic episode execution. Zero values take the
// episode driver's and the toolchain resolver's defaults.
type AgenticConfig struct {
	MaxTurns     int
	MaxTokens    int
	ContextLimit int
	Timeout      time.Duration
	PythonBin    string
	Node         string
	Transcripts  string
}

// agenticRun is the per-run resolution of everything an agentic task needs:
// the episode bounds plus one toolchain per language, resolved serially
// before workers start so parallel episodes never race into the cache.
type agenticRun struct {
	maxTurns     int
	maxTokens    int
	contextLimit int
	timeout      time.Duration
	transcripts  string
	toolchains   map[string]*agentic.Toolchain
}

func (r *Runner) prepareAgentic(ad dataset.AgenticDataset) *agenticRun {
	langs := map[string]bool{}
	for i := 0; i < ad.Len(); i++ {
		if rec := ad.AgenticAt(i); rec != nil {
			langs[rec.Lang] = true
		}
	}
	var names []string
	for l := range langs {
		names = append(names, l)
	}
	sort.Strings(names)
	run := &agenticRun{
		maxTurns:     r.Agentic.MaxTurns,
		maxTokens:    r.Agentic.MaxTokens,
		contextLimit: r.Agentic.ContextLimit,
		timeout:      r.Agentic.Timeout,
		transcripts:  r.Agentic.Transcripts,
		toolchains:   map[string]*agentic.Toolchain{},
	}
	tcCfg := agentic.ToolchainConfig{
		PythonBin: r.Agentic.PythonBin,
		Node:      r.Agentic.Node,
		Provision: true,
	}
	for _, l := range names {
		tc := agentic.ResolveToolchain(l, tcCfg)
		run.toolchains[l] = tc
		if tc.Note != "" {
			fmt.Printf("  toolchain [%s]: %s\n", l, tc.Note)
		}
	}
	return run
}

// processAgenticTask drives one agentic task: workspace, episode, scoring.
// It returns nil when the run was cancelled, leaving the task pending.
func (r *Runner) processAgenticTask(ctx context.Context, sr ServerRunner, ad dataset.AgenticDataset,
	task state.TaskRef, ag *agenticRun) *state.Case {
	rec := ad.AgenticAt(task.ProblemIdx)
	prompt := ad.PromptAt(task.ProblemIdx)
	expected := ad.ExpectedAt(task.ProblemIdx)
	qtext := ad.QuestionTextAt(task.ProblemIdx)

	wsDir, err := os.MkdirTemp("", "agentic-")
	if err != nil {
		return r.agenticErrorCase(sr, task, prompt, expected, qtext, fmt.Sprintf("workspace: %v", err))
	}
	defer os.RemoveAll(wsDir)
	if err := agentic.Materialise(rec.Files, wsDir); err != nil {
		return r.agenticErrorCase(sr, task, prompt, expected, qtext, fmt.Sprintf("materialise: %v", err))
	}
	ws, err := agentic.NewWorkspace(wsDir)
	if err != nil {
		return r.agenticErrorCase(sr, task, prompt, expected, qtext, fmt.Sprintf("workspace: %v", err))
	}

	tc := ag.toolchains[rec.Lang]
	if tc == nil {
		return r.agenticErrorCase(sr, task, prompt, expected, qtext,
			fmt.Sprintf("no toolchain resolved for lang %q", rec.Lang))
	}
	linter := agentic.NewLinter(ws, tc, ag.timeout)
	tb := agentic.NewToolBox(ws, linter.RunCtx)

	chat := func(ctx context.Context, messages []provider.Message, tools []map[string]any) (*provider.Completion, error) {
		sampling := r.Sampling
		if ag.maxTokens > 0 {
			mt := ag.maxTokens
			sampling.MaxTokens = &mt
		}
		req := provider.ChatRequest{
			Model:    r.modelOrDefault(),
			Messages: messages,
			Sampling: sampling,
			Tools:    tools,
		}
		return provider.CompleteWithRetry(ctx, sr.Provider, req, r.Retries, r.RetryDelay)
	}

	metrics, messages := agentic.RunEpisode(ctx, rec.Lang, prompt, tb, chat,
		agentic.EpisodeOptions{MaxTurns: ag.maxTurns, ContextLimit: ag.contextLimit})

	switch metrics.StopReason {
	case "cancelled":
		return nil
	case "request_failed":
		return &state.Case{
			TaskID:       task.TaskID,
			Prompt:       prompt,
			Expected:     expected,
			QuestionText: qtext,
			ServerName:   sr.Name,
			ChunkIdx:     task.ChunkIdx,
			ProblemIdx:   task.ProblemIdx,
			Status:       state.StatusServerError,
			GraderLog:    map[string]any{"error": metrics.Error, "episode": episodeLog(metrics)},
		}
	}

	finalFiles := ws.Snapshot()
	outcome := agentic.RunTestsAgainst(ctx, finalFiles, rec.Tests, rec.Lang, tc, wsDir, ag.timeout)
	if ctx.Err() != nil {
		return nil
	}
	score := agentic.Score(rec, outcome.Tests)

	log := map[string]any{
		"reason":         agentic.VerdictCause(score),
		"fail_to_pass":   fmt.Sprintf("%d/%d", score.F2PPassed, score.F2PTotal),
		"pass_to_pass":   fmt.Sprintf("%d/%d", score.P2PPassed, score.P2PTotal),
		"changed_files":  agentic.ChangedFiles(rec.Files, finalFiles),
		"episode":        episodeLog(metrics),
		"finish_summary": tb.FinishSummary(),
	}
	if outcome.Error != "" {
		log["test_error"] = outcome.Error
	}
	if len(score.Regressions) > 0 {
		log["regressions"] = score.Regressions
	}
	if ag.transcripts != "" {
		meta := fmt.Sprintf("%s · %s · stop=%s · turns=%d", task.TaskID, rec.Lang, metrics.StopReason, metrics.Turns)
		if j, h, err := agentic.WriteTranscript(messages, ag.transcripts, task.TaskID, meta); err == nil {
			log["transcripts"] = map[string]any{"json": j, "html": h}
		}
	}

	return &state.Case{
		TaskID:       task.TaskID,
		Prompt:       prompt,
		Expected:     expected,
		QuestionText: qtext,
		Response:     tb.FinishSummary(),
		Answer:       agentic.VerdictCause(score),
		Correct:      score.Resolved,
		Status:       state.StatusOK,
		GraderLog:    log,
		ServerName:   sr.Name,
		ChunkIdx:     task.ChunkIdx,
		ProblemIdx:   task.ProblemIdx,
		Tokens:       intPtr(metrics.CompletionTokens),
	}
}

// episodeLog flattens one episode's metrics into a JSON-friendly record.
func episodeLog(m agentic.EpisodeMetrics) map[string]any {
	log := map[string]any{
		"stop_reason":       m.StopReason,
		"turns":             m.Turns,
		"tool_calls":        m.ToolCalls,
		"tool_errors":       m.ToolErrors,
		"edits":             m.Edits,
		"escape_attempts":   m.EscapeAttempts,
		"finished":          m.Finished,
		"bad_tool_json":     m.BadToolJSON,
		"nudges":            m.Nudges,
		"prompt_tokens":     m.PromptTokens,
		"completion_tokens": m.CompletionTokens,
		"peak_context":      m.PeakContext,
		"truncated_turns":   m.TruncatedTurns,
		"per_tool":          m.PerTool,
	}
	if m.Error != "" {
		log["error"] = m.Error
	}
	return log
}

func (r *Runner) agenticErrorCase(sr ServerRunner, task state.TaskRef, prompt, expected, qtext, msg string) *state.Case {
	return &state.Case{
		TaskID:       task.TaskID,
		Prompt:       prompt,
		Expected:     expected,
		QuestionText: qtext,
		ServerName:   sr.Name,
		ChunkIdx:     task.ChunkIdx,
		ProblemIdx:   task.ProblemIdx,
		Status:       state.StatusServerError,
		GraderLog:    map[string]any{"error": msg},
	}
}
