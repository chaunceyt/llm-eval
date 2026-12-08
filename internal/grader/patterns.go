// Package grader scores model responses against gold values. Several strategies
// are provided: regex answer extraction, an LLM judge, an external CLI script,
// and (for code suites) execution against the suite's own tests.
package grader

// GraderPatterns are the answer-extraction regexes for the regex grader, keyed
// by suite type. A suite absent here has no regex pattern and must use another
// grader.
var GraderPatterns = map[string]string{
	"aime":     `\boxed{(\d+)}|\b(\d+)\b`,
	"aime2025": `\boxed{(\d+)}|\b(\d+)\b`,
	"aime2026": `\boxed{(\d+)}|\b(\d+)\b`,
	"gsm8k":    `\b(\d+)\b`,
}

// boxedPattern prefers an explicit boxed answer for the math suites.
const boxedPattern = `\\boxed{([^}]+)}`

// sampleAnswers are few-shot exemplars for the LLM judge, keyed by suite type.
var sampleAnswers = map[string][]string{
	"aime":     {"42", "-123", "999"},
	"aime2025": {"42", "-123", "999"},
	"aime2026": {"42", "-123", "999"},
	"gsm8k":    {"42", "-123", "999"},
	"gpqa":     {"A", "D", "C"},
}
