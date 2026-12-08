package agentic

import (
	"context"
	"encoding/json"
	"fmt"

	"llm-eval/internal/provider"
)

// systemPrompt frames the episode. The repository already has tests the agent
// can neither see nor run; the only feedback is lint, and the only way out is
// finish.
const systemPrompt = `You are an expert %s engineer working in an existing repository.

Resolve the user's request by editing files with the tools provided.

How this session works:
- You are working autonomously. There is no human watching; nobody will answer
  questions, approve a plan, or read progress reports.
- Every reply you send must contain at least one tool call until the task is
  done. A reply that contains only text does nothing: no work happens and the
  turn is wasted. Do not stop to describe what you are about to do; do it.
- The session ends only when you call ` + "`finish`" + `. Call it once the change is
  made, and not before. Only the files as you leave them are evaluated.

Important constraints:
- You cannot run the code, the tests, or any shell command. The only feedback
  available is the ` + "`lint`" + ` tool, which reports syntax and type problems.
- The repository already has a test suite that will be run against your work
  after you finish, but you cannot see it or run it. Do not create test files.
- Read enough of the code to understand it before editing. A change that only
  makes the symptom go away will usually fail the tests.
- Make the smallest correct change. Do not reformat or refactor unrelated code.

Keep calling tools until the change is complete, then call ` + "`finish`" + `.`

// nudge follows any text-only reply: nothing happened, and there is no human
// to respond to prose.
const nudge = ("Your last reply contained no tool call, so nothing happened. There is " +
	"no human in this session to respond to text. If your change is " +
	"complete, call `finish`. Otherwise continue working by calling the " +
	"tools; do not reply with text alone.")

// ChatFn performs one completion of the conversation. The caller supplies it
// so this package stays free of HTTP concerns; the retry policy belongs there.
type ChatFn func(ctx context.Context, messages []provider.Message, tools []map[string]any) (*provider.Completion, error)

// EpisodeOptions bounds one episode. Zero values mean: maxTurns defaults to
// 50, no context limit, and three nudges.
type EpisodeOptions struct {
	MaxTurns     int
	ContextLimit int
	MaxNudges    int
}

func (o *EpisodeOptions) normalized() EpisodeOptions {
	out := *o
	if out.MaxTurns <= 0 {
		out.MaxTurns = 50
	}
	if out.MaxNudges <= 0 {
		out.MaxNudges = 3
	}
	return out
}

// EpisodeMetrics records how an episode went.
type EpisodeMetrics struct {
	StopReason       string
	Turns            int
	ToolCalls        int
	ToolErrors       int
	Edits            int
	EscapeAttempts   int
	Finished         bool
	BadToolJSON      int
	Nudges           int
	PromptTokens     int
	CompletionTokens int
	PeakContext      int
	TruncatedTurns   int
	PerTool          map[string]int
	Error            string
}

// RunEpisode drives one multi-turn tool-calling episode over a workspace.
// lang names the language for the system prompt; promptText is the rendered
// task prompt (repository overview plus instruction).
func RunEpisode(ctx context.Context, lang, promptText string, tb *ToolBox,
	chat ChatFn, opts EpisodeOptions) (EpisodeMetrics, []provider.Message) {
	opts = opts.normalized()
	tb.ctx = ctx
	tools := ToolSchemas()
	messages := []provider.Message{
		{Role: provider.RoleSystem, Content: fmt.Sprintf(systemPrompt, lang)},
		{Role: provider.RoleUser, Content: promptText},
	}
	var m EpisodeMetrics
	m.PerTool = map[string]int{}

	idSeq := 0
	usedIDs := map[string]bool{}
	uniqueID := func(id string) string {
		if id == "" {
			id = fmt.Sprintf("call_%d", idSeq)
			idSeq++
		}
		for n := 2; usedIDs[id]; n++ {
			id = fmt.Sprintf("%s-%d", id, n)
		}
		usedIDs[id] = true
		return id
	}

	stop := ""
	for turn := 0; turn < opts.MaxTurns && stop == ""; turn++ {
		m.Turns = turn + 1
		reply, err := chat(ctx, messages, tools)
		if err != nil {
			if ctx.Err() != nil {
				stop, m.Error = "cancelled", err.Error()
				break
			}
			stop, m.Error = "request_failed", err.Error()
			break
		}
		m.PromptTokens += reply.Usage.PromptTokens
		m.CompletionTokens += reply.Usage.CompletionTokens
		if pt := reply.Usage.PromptTokens + reply.Usage.CompletionTokens; pt > m.PeakContext {
			m.PeakContext = pt
		}
		if reply.FinishReason == "length" {
			m.TruncatedTurns++
		}
		calls := make([]provider.ToolCall, len(reply.ToolCalls))
		for i, tc := range reply.ToolCalls {
			tc.ID = uniqueID(tc.ID)
			calls[i] = tc
		}
		msg := provider.Message{
			Role:    provider.RoleAssistant,
			Content: reply.Content,
		}
		if reply.Reasoning != "" {
			msg.Reasoning = reply.Reasoning
		}
		if len(calls) > 0 {
			msg.ToolCalls = calls
		}
		messages = append(messages, msg)

		if len(calls) == 0 {
			if tb.finished {
				stop = "finished"
				break
			}
			if m.Nudges >= opts.MaxNudges {
				stop = "no_tool_calls"
				break
			}
			m.Nudges++
			messages = append(messages, provider.Message{Role: provider.RoleUser, Content: nudge})
			continue
		}

		for _, tc := range calls {
			args := tc.Function.Arguments
			argsOK := args == "" || json.Valid([]byte(args))
			output := tb.Dispatch(tc.Function.Name, args)
			if !argsOK {
				m.BadToolJSON++
			}
			messages = append(messages, provider.Message{
				Role:       provider.RoleTool,
				ToolCallID: tc.ID,
				Content:    output,
			})
		}

		if tb.finished {
			stop = "finished"
			break
		}
		if opts.ContextLimit > 0 && m.PeakContext > opts.ContextLimit {
			stop = "context_limit"
		}
	}
	if stop == "" {
		stop = "max_turns"
	}
	m.StopReason = stop
	m.ToolCalls = tb.calls
	m.ToolErrors = tb.errors
	m.Edits = tb.edits
	m.EscapeAttempts = tb.escapeAttempts()
	m.Finished = tb.finished
	m.PerTool = tb.perTool
	return m, messages
}
