// Package report renders evaluation output: console progress and summaries, and
// the HTML report. It reads state records but does not mutate them.
package report

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"llm-eval/internal/state"
)

// ProgressLine formats one completed task as a console progress row.
func ProgressLine(c *state.Case, datasetType string, isCode bool, processed, total, nCorrect int) string {
	dispExpected, dispAnswer := displayPair(c, datasetType, isCode)
	tokens := "N/A"
	if c.Tokens != nil {
		tokens = strconv.Itoa(*c.Tokens)
	}
	tps := "N/A"
	if c.TPSGen != nil {
		tps = strconv.FormatFloat(*c.TPSGen, 'f', 1, 64)
	}
	tgen := "n/a"
	if c.TGenMS != nil {
		tgen = strconv.FormatFloat(*c.TGenMS/1000, 'f', 1, 64)
	}
	symbol := "✗"
	switch {
	case c.Correct:
		symbol = "✓"
	case c.Status == state.StatusServerError:
		symbol = "⚠"
	}
	ratio := 0.0
	if processed > 0 {
		ratio = float64(nCorrect) / float64(processed)
	}
	return fmt.Sprintf(
		"%3d/%3d  %-20s %-9s   %-40s    %-16s %-28s %-6s %-6s %-8s %s  [%3d/%3d, %.3f]  %s",
		processed, total, c.TaskID, strings.ToUpper(datasetType), truncQuestion(c.QuestionText),
		dispExpected, dispAnswer, tokens, tps, tgen, symbol,
		nCorrect, processed, ratio, c.ServerName,
	)
}

// displayPair chooses the (gold, answer) columns. Code suites carry a whole
// harness as gold and a whole program as answer, so show the task id and the
// failure cause instead.
func displayPair(c *state.Case, datasetType string, isCode bool) (string, string) {
	if !isCode {
		ans := c.Answer
		if ans == "" {
			ans = "N/A"
		}
		return c.Expected, ans
	}
	expected := datasetType
	var harness struct {
		TaskID string `json:"task_id"`
	}
	if err := json.Unmarshal([]byte(c.Expected), &harness); err == nil && harness.TaskID != "" {
		expected = harness.TaskID
	}
	reason := mapString(c.GraderLog, "reason")
	if c.Correct {
		reason = "ok"
	}
	if reason == "" {
		reason = "N/A"
	}
	return expected, clip(reason, 28)
}

func truncQuestion(q string) string {
	first := ""
	for _, ln := range strings.Split(q, "\n") {
		if strings.TrimSpace(ln) != "" {
			first = ln
			break
		}
	}
	if len(first) > 43 {
		return first[:43] + "..."
	}
	return first + strings.Repeat(" ", 43-len(first)) + "..."
}

// Summary renders the closing accuracy summary.
func Summary(st *state.State) []string {
	completed := st.CompletedCases()
	correct := 0
	for _, c := range completed {
		if c.Correct {
			correct++
		}
	}
	total := len(completed)

	var lines []string
	lines = append(lines, strings.Repeat("=", 60))
	if total == 0 {
		lines = append(lines, "Results: 0/0 correct (0.0%)")
	} else {
		lo, hi := st.AccuracyCI()
		lines = append(lines, fmt.Sprintf(
			"Results: %d/%d correct (%.1f%%) [%.1f%%, %.1f%%]",
			correct, total, float64(correct)/float64(total)*100, lo*100, hi*100))
	}
	lines = append(lines, strings.Repeat("=", 60))
	if n := st.ServerErrorCount(); n > 0 {
		lines = append(lines, fmt.Sprintf("Server errors: %d (not counted in accuracy; resume to retry)", n))
	}
	return lines
}

// PassAtK reports pass@k estimates and a failure breakdown, grouping results by
// problem so multi-sample runs (nCases a multiple of the suite size) yield an
// unbiased estimator.
func PassAtK(st *state.State) []string {
	type acc struct {
		idx   int
		flags []bool
	}
	byProblem := map[int]*acc{}
	reasons := map[string]int{}
	for _, c := range completedAll(st) {
		a := byProblem[c.ProblemIdx]
		if a == nil {
			a = &acc{idx: c.ProblemIdx}
			byProblem[c.ProblemIdx] = a
		}
		a.flags = append(a.flags, c.Correct)
		if !c.Correct {
			status := mapString(c.GraderLog, "status")
			if status == "" {
				status = c.Status
			}
			if status == state.StatusOK {
				status = "incorrect"
			}
			reasons[status]++
		}
	}
	if len(byProblem) == 0 {
		return nil
	}
	n := 1 << 30
	for _, a := range byProblem {
		if len(a.flags) < n {
			n = len(a.flags)
		}
	}
	nProblems := len(byProblem)

	var lines []string
	lines = append(lines, strings.Repeat("=", 60))
	lines = append(lines, fmt.Sprintf("  %d problems, %d sample(s) each", nProblems, n))
	lines = append(lines, strings.Repeat("=", 60))

	kSet := map[int]bool{1: true, 5: true, 10: true, 100: true, n: true}
	var ks []int
	for k := range kSet {
		ks = append(ks, k)
	}
	sort.Ints(ks)
	for _, k := range ks {
		if k > n {
			continue
		}
		sum := 0.0
		for _, a := range byProblem {
			sum += passAtK(len(a.flags), countTrue(a.flags), k)
		}
		lines = append(lines, fmt.Sprintf("  pass@%-4d %.4f", k, sum/float64(nProblems)))
	}

	if n == 1 {
		solved := 0
		for _, a := range byProblem {
			if a.flags[0] {
				solved++
			}
		}
		lo, hi := wilson(solved, nProblems)
		lines = append(lines, fmt.Sprintf("  %d/%d solved   95%% CI [%.4f, %.4f]", solved, nProblems, lo, hi))
	}

	tTotal, tPassed := 0, 0
	for _, c := range completedAll(st) {
		if v := mapInt(c.GraderLog, "tests_total"); v > 0 {
			tTotal += v
		} else {
			tTotal += nTestsFromExpected(c.Expected)
		}
		tPassed += mapInt(c.GraderLog, "tests_passed")
	}
	if tTotal > 0 {
		lines = append(lines, fmt.Sprintf("\n  test methods passed  %d/%d  (%.4f)", tPassed, tTotal, float64(tPassed)/float64(tTotal)))
	}

	if len(reasons) > 0 {
		lines = append(lines, "\n  failures by cause:")
		type kv struct {
			k string
			v int
		}
		var rks []kv
		for k, v := range reasons {
			rks = append(rks, kv{k, v})
		}
		sort.Slice(rks, func(i, j int) bool { return rks[i].v > rks[j].v })
		for _, kv := range rks {
			lines = append(lines, fmt.Sprintf("    %-12s %d", kv.k, kv.v))
		}
	}
	return lines
}

// completedAll returns every completed record (the report reads all, not just
// the current run's slice).
func completedAll(st *state.State) []*state.Case {
	out := []*state.Case{}
	for _, c := range st.CompletedCases() {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ProblemIdx < out[j].ProblemIdx })
	return out
}

// passAtK is the unbiased pass@k estimator: 1 - C(n-c,k)/C(n,k), evaluated as
// the product of (1 - c/i) over i = n-k+1..n so it stays stable for large n.
func passAtK(n, c, k int) float64 {
	if n-c < k {
		return 1.0
	}
	prod := 1.0
	for i := n - k + 1; i <= n; i++ {
		prod *= 1.0 - float64(c)/float64(i)
	}
	return 1.0 - prod
}

// wilson is a local Wilson score interval for the solved/total proportion.
func wilson(correct, total int) (float64, float64) {
	if total == 0 {
		return 0, 1
	}
	p := float64(correct) / float64(total)
	z := 1.96
	z2 := z * z / float64(total)
	center := (p + z2/2) / (1 + z2)
	margin := z * math.Sqrt((p*(1-p)+z2/4)/float64(total)) / (1 + z2)
	return center - margin, center + margin
}

func countTrue(b []bool) int {
	n := 0
	for _, v := range b {
		if v {
			n++
		}
	}
	return n
}

func mapString(m map[string]any, k string) string {
	if m == nil {
		return ""
	}
	s, _ := m[k].(string)
	return s
}

func mapInt(m map[string]any, k string) int {
	if m == nil {
		return 0
	}
	switch v := m[k].(type) {
	case float64:
		return int(v)
	case int:
		return v
	}
	return 0
}

func nTestsFromExpected(expected string) int {
	var h struct {
		NTests int `json:"n_tests"`
	}
	if err := json.Unmarshal([]byte(expected), &h); err != nil {
		return 0
	}
	return h.NTests
}

func clip(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}
