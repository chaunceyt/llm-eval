package report

import (
	"encoding/json"
	"fmt"
	"html"
	"os"
	"sort"
	"strconv"
	"strings"

	"llm-eval/internal/state"
)

// WriteHTML renders the accumulated state as a self-contained HTML document:
// an accuracy summary, the pass@k block when multi-sampling was used, and one
// collapsible record per task. Tasks without a record are shown as pending,
// populated through fill when provided.
func WriteHTML(st *state.State, fill state.CaseFiller, path string) error {
	var b strings.Builder

	title := fmt.Sprintf("%s — %s", st.DatasetType, st.ModelName)
	b.WriteString("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n")
	b.WriteString("<meta charset=\"utf-8\">\n")
	b.WriteString(fmt.Sprintf("<title>%s</title>\n", esc(title)))
	b.WriteString(fmt.Sprintf("<style>%s</style>\n", css))
	b.WriteString("</head>\n<body>\n")

	b.WriteString(fmt.Sprintf("<h1>%s</h1>\n", esc(title)))
	writeSummary(&b, st)

	if lines := PassAtK(st); lines != nil {
		b.WriteString(fmt.Sprintf("<h2>pass@k</h2>\n<pre class=\"block\">%s</pre>\n", esc(strings.Join(lines, "\n"))))
	}

	b.WriteString("<h2>Tasks</h2>\n")
	tasks := make([]string, 0, len(st.Tasks))
	for _, t := range st.Tasks {
		tasks = append(tasks, t.TaskID)
	}
	sort.Strings(tasks)
	for _, id := range tasks {
		writeCase(&b, st, fill, id)
	}

	b.WriteString("</body>\n</html>\n")
	return os.WriteFile(path, []byte(b.String()), 0o644)
}

func writeSummary(b *strings.Builder, st *state.State) {
	completed := st.CompletedCases()
	correct := 0
	for _, c := range completed {
		if c.Correct {
			correct++
		}
	}
	total := len(completed)
	lo, hi := st.AccuracyCI()

	b.WriteString("<section class=\"summary\">\n")
	if total == 0 {
		b.WriteString("<p>Results: 0/0 correct</p>\n")
	} else {
		b.WriteString(fmt.Sprintf(
			"<p>Results: %d/%d correct (%.1f%%) &nbsp; 95%% CI [%.1f%%, %.1f%%]</p>\n",
			correct, total, float64(correct)/float64(total)*100, lo*100, hi*100))
	}
	if n := st.ServerErrorCount(); n > 0 {
		b.WriteString(fmt.Sprintf("<p class=\"warn\">Server errors: %d (not counted in accuracy)</p>\n", n))
	}
	if sc := escJSON(st.SamplingConfig); sc != "" {
		b.WriteString(fmt.Sprintf("<p>Sampling: <code>%s</code></p>\n", sc))
	}
	b.WriteString("</section>\n")
}

func writeCase(b *strings.Builder, st *state.State, fill state.CaseFiller, taskID string) {
	c := st.Record(taskID)
	symbol := "•"
	cls := "pending"
	if c != nil {
		switch {
		case c.Status != state.StatusOK:
			symbol = "⚠"
			cls = "error"
		case c.Correct:
			symbol = "✓"
			cls = "ok"
		default:
			symbol = "✗"
			cls = "bad"
		}
	} else {
		c = &state.Case{TaskID: taskID, Status: state.StatusPending, GraderLog: map[string]any{}}
		if fill != nil {
			taskIdx := parseTaskIndex(taskID)
			c.Prompt, c.Expected, c.QuestionText = fill(taskIdx)
		}
	}

	b.WriteString(fmt.Sprintf("<details class=\"case %s\">\n<summary>", cls))
	b.WriteString(fmt.Sprintf("%s <code>%s</code>", symbol, esc(taskID)))
	if q := firstLine(c.QuestionText); q != "" {
		b.WriteString(fmt.Sprintf(" <span class=\"q\">%s</span>", esc(clipRunes(q, 120))))
	}
	if c.Status == state.StatusOK {
		b.WriteString(fmt.Sprintf(" <span class=\"pair\">expected <code>%s</code> · answer <code>%s</code></span>",
			esc(clipRunes(c.Expected, 60)), esc(clipRunes(displayAnswer(c), 60))))
	} else if c.Status == state.StatusPending {
		b.WriteString(" <span class=\"pair\">pending</span>")
	} else {
		b.WriteString(fmt.Sprintf(" <span class=\"pair\">%s</span>", esc(c.Status)))
	}
	if c.Tokens != nil {
		b.WriteString(fmt.Sprintf(" <span class=\"meta\">%d tok", *c.Tokens))
	}
	if c.TPSGen != nil {
		b.WriteString(fmt.Sprintf(", %.1f tok/s", *c.TPSGen))
	}
	if c.Tokens != nil || c.TPSGen != nil {
		b.WriteString("</span>")
	}
	if c.ServerName != "" {
		b.WriteString(fmt.Sprintf(" <span class=\"meta\">@%s</span>", esc(c.ServerName)))
	}
	b.WriteString("</summary>\n")

	if c.QuestionText != "" {
		b.WriteString(fmt.Sprintf("<pre class=\"question\">Question\n%s</pre>\n", esc(c.QuestionText)))
	}
	if c.Status != state.StatusPending {
		b.WriteString(fmt.Sprintf("<pre>Expected\n%s</pre>\n", esc(c.Expected)))
		if c.Response != "" {
			b.WriteString(fmt.Sprintf("<pre>Response\n%s</pre>\n", esc(c.Response)))
		}
		if c.Reasoning != "" {
			b.WriteString(fmt.Sprintf("<pre>Reasoning\n%s</pre>\n", esc(c.Reasoning)))
		}
		if raw := escJSON(c.GraderLog); raw != "" {
			b.WriteString(fmt.Sprintf("<pre>Grader log\n%s</pre>\n", raw))
		}
	}
	b.WriteString("</details>\n")
}

// displayAnswer favors the extracted answer over the raw response.
func displayAnswer(c *state.Case) string {
	if c.Answer != "" {
		return c.Answer
	}
	return lastLine(c.Response)
}

func firstLine(s string) string {
	for _, ln := range strings.Split(s, "\n") {
		if strings.TrimSpace(ln) != "" {
			return ln
		}
	}
	return ""
}

func lastLine(s string) string {
	lines := strings.Split(s, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if strings.TrimSpace(lines[i]) != "" {
			return lines[i]
		}
	}
	return ""
}

func clipRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return fmt.Sprintf("%s…", string(r[:n]))
}

// parseTaskIndex extracts the trailing problem index from a task id of the
// form "{type}_{chunk:03d}_{problem:03d}".
func parseTaskIndex(taskID string) int {
	parts := strings.Split(taskID, "_")
	if len(parts) < 3 {
		return 0
	}
	n, _ := strconv.Atoi(parts[len(parts)-1])
	return n
}

func esc(s string) string { return html.EscapeString(s) }

func escJSON(v any) string {
	if v == nil {
		return ""
	}
	raw, err := json.Marshal(v)
	if err != nil {
		return ""
	}
	return esc(string(raw))
}

const css = `
body { font: 14px/1.45 ui-monospace, "SF Mono", Menlo, Consolas, monospace; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #1a1a1a; }
h1 { font-size: 1.3rem; } h2 { font-size: 1.1rem; margin-top: 2rem; }
pre { background: #f4f4f4; border: 1px solid #ddd; border-radius: 4px; padding: .6rem .8rem; white-space: pre-wrap; word-break: break-word; }
pre.block { font-size: 13px; }
.summary p { margin: .2rem 0; }
.warn { color: #8a6d00; }
details.case { border: 1px solid #ddd; border-radius: 4px; margin: .35rem 0; padding: .2rem .6rem; }
details.case > summary { cursor: pointer; }
details.case.ok > summary { color: #14531b; }
details.case.bad > summary { color: #7a1f1f; }
details.case.error > summary { color: #8a6d00; }
details.case.pending > summary { color: #666; }
.q { color: #555; }
.pair code { background: none; border: 0; padding: 0; }
.meta { color: #888; font-size: .85em; }
.question { max-height: 8rem; overflow: auto; }
`
