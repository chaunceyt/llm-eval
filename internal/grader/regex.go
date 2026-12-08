package grader

import (
	"regexp"
	"strings"
)

// RegexGrader extracts an answer from a response with a regex and compares it
// to the gold value. For the math suites an explicit boxed answer is preferred.
type RegexGrader struct {
	datasetType string
	pattern     *regexp.Regexp
	patternStr  string
}

// NewRegex builds a regex grader for a suite type. A nil pattern results when
// the suite has no extraction regex.
func NewRegex(datasetType string) *RegexGrader {
	g := &RegexGrader{datasetType: datasetType}
	if pat, ok := GraderPatterns[datasetType]; ok {
		g.pattern = regexp.MustCompile("(?i)" + pat)
		g.patternStr = pat
	}
	return g
}

func (g *RegexGrader) Type() string { return "regex" }

// Pattern reports the raw extraction pattern, when one applies.
func (g *RegexGrader) Pattern() string { return g.patternStr }

var boxedRe = regexp.MustCompile("(?i)" + boxedPattern)

// extract pulls the candidate answer out of a response, preferring a boxed
// answer for the math suites and otherwise scanning from the end of the text.
func (g *RegexGrader) extract(pred string) string {
	if g.pattern == nil {
		return ""
	}
	if g.datasetType == "aime" || g.datasetType == "aime2025" {
		if ms := boxedRe.FindAllStringSubmatch(pred, -1); len(ms) > 0 {
			if a := strings.TrimSpace(ms[len(ms)-1][1]); a != "" {
				return a
			}
		}
	}
	ms := g.pattern.FindAllStringSubmatch(pred, -1)
	for i := len(ms) - 1; i >= 0; i-- {
		groups := ms[i]
		a := groups[0]
		if a == "" && len(groups) > 1 {
			a = groups[1]
		}
		if a = strings.TrimSpace(a); a != "" {
			return a
		}
	}
	return ""
}

func (g *RegexGrader) Grade(gold, pred string) Result {
	answer := g.extract(pred)
	if answer == "" {
		return Result{Correct: false}
	}
	return Result{
		Correct: strings.TrimSpace(answer) == strings.TrimSpace(gold),
		Answer:  answer,
	}
}
