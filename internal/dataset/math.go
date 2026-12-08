package dataset

import (
	"fmt"
)

// mathSuite serves the AIME-style numeric-answer suites. The suites differ only
// in which fields carry the question and whether the answer is reduced to its
// leading numeric run.
type mathSuite struct {
	typeKey        string
	questionFields []string
	normalize      bool
	rows           []map[string]any
}

func newMathSuite(typeKey string, questionFields []string, normalize bool, source string) (*mathSuite, error) {
	rows, err := LoadRows(source)
	if err != nil {
		return nil, fmt.Errorf("aime-family (%s): %w", typeKey, err)
	}
	m := &mathSuite{
		typeKey:        typeKey,
		questionFields: questionFields,
		normalize:      normalize,
		rows:           rows,
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("aime-family (%s): no questions in %s", typeKey, source)
	}
	for i, rec := range rows {
		if m.questionText(rec) == "" {
			return nil, fmt.Errorf("aime-family (%s): record %d has no question text", typeKey, i)
		}
	}
	return m, nil
}

// NewAime loads the AIME suite (question under problem or question).
func NewAime(source string) (Dataset, error) {
	return newMathSuite("aime", []string{"problem", "question"}, true, source)
}

// NewAime2025 loads the AIME2025 suite. A local export is expected to carry both
// halves in one file.
func NewAime2025(source string) (Dataset, error) {
	return newMathSuite("aime2025", []string{"question"}, true, source)
}

// NewAime2026 loads the AIME2026 suite, whose answers are not digit-reduced.
func NewAime2026(source string) (Dataset, error) {
	return newMathSuite("aime2026", []string{"problem"}, false, source)
}

func (m *mathSuite) Type() string { return m.typeKey }
func (m *mathSuite) Len() int     { return len(m.rows) }

func (m *mathSuite) questionText(rec map[string]any) string {
	for _, f := range m.questionFields {
		if v, ok := rec[f]; ok {
			if s := asText(v); s != "" {
				return s
			}
		}
	}
	return ""
}

func (m *mathSuite) QuestionTextAt(i int) string { return m.questionText(m.rows[i]) }

func (m *mathSuite) PromptAt(i int) string {
	return RenderTemplate(Templates[m.typeKey], map[string]string{
		"question": m.questionText(m.rows[i]),
	})
}

func (m *mathSuite) ExpectedAt(i int) string {
	return expectedAnswer(m.rows[i]["answer"], m.normalize)
}
