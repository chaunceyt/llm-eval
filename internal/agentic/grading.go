package agentic

import (
	"fmt"
	"sort"

	"llm-eval/internal/dataset"
)

// ScoreResult judges one task's outcome.
type ScoreResult struct {
	Resolved    bool
	F2PPassed   int
	F2PTotal    int
	P2PPassed   int
	P2PTotal    int
	Regressions []string
	Partial     float64
}

// Score judges the outcomes: resolved means every test that was failing now
// passes and nothing previously passing broke. Tasks with several independent
// defects report the fraction of target tests passed alongside.
func Score(t *dataset.TaskRecord, outcomes map[string]string) ScoreResult {
	passing := func(id string) bool { return outcomes[id] == "pass" }
	f2pOK := 0
	for _, id := range t.FailToPass {
		if passing(id) {
			f2pOK++
		}
	}
	p2pOK := 0
	var regressions []string
	for _, id := range t.PassToPass {
		if passing(id) {
			p2pOK++
		} else {
			regressions = append(regressions, id)
		}
	}
	resolved := f2pOK == len(t.FailToPass) && len(regressions) == 0 && len(t.FailToPass) > 0
	partial := 0.0
	if len(t.FailToPass) > 0 {
		partial = float64(f2pOK) / float64(len(t.FailToPass))
	}
	return ScoreResult{
		Resolved:    resolved,
		F2PPassed:   f2pOK,
		F2PTotal:    len(t.FailToPass),
		P2PPassed:   p2pOK,
		P2PTotal:    len(t.PassToPass),
		Regressions: regressions,
		Partial:     partial,
	}
}

// VerdictCause renders the answer-column cause for one outcome.
func VerdictCause(s ScoreResult) string {
	switch {
	case s.Resolved:
		return "resolved"
	case len(s.Regressions) > 0:
		return "regressed"
	case s.F2PPassed > 0:
		return fmt.Sprintf("partial(%d/%d)", s.F2PPassed, s.F2PTotal)
	default:
		return "unresolved"
	}
}

// ChangedFiles reports files whose contents moved between two snapshots:
// modified files first, then deletions, each sorted, mirroring the original
// harness' accounting.
func ChangedFiles(original, final map[string]string) []string {
	var modified, deleted []string
	for k, v := range final {
		if original[k] != v {
			modified = append(modified, k)
		}
	}
	for k := range original {
		if _, ok := final[k]; !ok {
			deleted = append(deleted, k)
		}
	}
	sort.Strings(modified)
	sort.Strings(deleted)
	return append(modified, deleted...)
}
