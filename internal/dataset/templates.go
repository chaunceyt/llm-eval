// Package dataset loads evaluation suites from local source files and exposes
// the question/answer/prompt surface the run loop and graders consume.
//
// Sources are local files only: JSONL, a JSON array, or CSV. There is no
// network fetch; point --dataset-source at a downloaded export.
package dataset

import (
	"sort"
	"strings"
)

// solveTemplate is shared by the AIME-style math suites.
const solveTemplate = `Solve the following math problem step by step. Put your answer inside \boxed{}.

{question}

Remember to put your answer inside \boxed{}.
`

const gsm8kTemplate = `{question}
Please reason step by step, and put your final numeric answer within \boxed{} without any extra characters.
`

const gpqaTemplate = `Answer the following multiple choice question. The last line of your response should be in the following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').

{Question}

A) {A}
B) {B}
C) {C}
D) {D}
`

// Templates maps a suite type to its prompt template.
var Templates = map[string]string{
	"aime":     solveTemplate,
	"aime2025": solveTemplate,
	"aime2026": solveTemplate,
	"gsm8k":    gsm8kTemplate,
	"gpqa":     gpqaTemplate,
}

// RenderTemplate substitutes {name} placeholders with values, replacing longer
// names first so no token is a prefix of another.
func RenderTemplate(tmpl string, vals map[string]string) string {
	names := make([]string, 0, len(vals))
	for name := range vals {
		names = append(names, name)
	}
	sort.Slice(names, func(i, j int) bool { return len(names[i]) > len(names[j]) })
	out := tmpl
	for _, name := range names {
		out = strings.Replace(out, "{"+name+"}", vals[name], -1)
	}
	return out
}
