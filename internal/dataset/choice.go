package dataset

import (
	"fmt"
	"math/rand"
	"strings"
)

// gsm8kSuite serves GSM8K, whose answers carry a "####" marker before the gold.
type gsm8kSuite struct {
	rows []map[string]any
	gold []string
}

// NewGsm8k loads GSM8K from a local export.
func NewGsm8k(source string) (Dataset, error) {
	rows, err := LoadRows(source)
	if err != nil {
		return nil, fmt.Errorf("gsm8k: %w", err)
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("gsm8k: no questions in %s", source)
	}
	g := &gsm8kSuite{rows: rows, gold: make([]string, len(rows))}
	for i, rec := range rows {
		if questionField(rec, []string{"problem", "question"}) == "" {
			return nil, fmt.Errorf("gsm8k: record %d has no question text", i)
		}
		g.gold[i] = extractGsm8kGold(rec["answer"])
	}
	return g, nil
}

func (g *gsm8kSuite) Type() string { return "gsm8k" }
func (g *gsm8kSuite) Len() int     { return len(g.rows) }

func (g *gsm8kSuite) QuestionTextAt(i int) string {
	return questionField(g.rows[i], []string{"problem", "question"})
}

func (g *gsm8kSuite) PromptAt(i int) string {
	return RenderTemplate(Templates["gsm8k"], map[string]string{
		"question": g.QuestionTextAt(i),
	})
}

func (g *gsm8kSuite) ExpectedAt(i int) string { return g.gold[i] }

// extractGsm8kGold pulls the answer out of a "####"-delimited field and reduces
// it to its leading numeric run when one is present.
func extractGsm8kGold(raw any) string {
	text := asText(raw)
	parts := strings.Split(text, "####")
	if len(parts) > 1 {
		text = strings.TrimSpace(parts[len(parts)-1])
	}
	if n := normalizeNumber(text); n != "" {
		return n
	}
	return text
}

// questionField returns the first non-empty candidate field, as text.
func questionField(rec map[string]any, fields []string) string {
	for _, f := range fields {
		if v, ok := rec[f]; ok {
			if s := asText(v); s != "" {
				return s
			}
		}
	}
	return ""
}

// gpqaSuite serves GPQA multiple-choice, with options shuffled at load time.
type gpqaSuite struct {
	questions []string
	shuffled  [][]string
	letters   []string
}

const (
	gpqaQuestionCol = "Question"
	gpqaCorrectCol  = "Correct Answer"
)

// NewGpqa loads GPQA from a local CSV export and shuffles each question's
// options with the given seed.
func NewGpqa(source string, seed int64) (Dataset, error) {
	rows, err := LoadRows(source)
	if err != nil {
		return nil, fmt.Errorf("gpqa: %w", err)
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("gpqa: no questions in %s", source)
	}
	g := &gpqaSuite{
		questions: make([]string, 0, len(rows)),
		shuffled:  make([][]string, 0, len(rows)),
		letters:   make([]string, 0, len(rows)),
	}
	rng := rand.New(rand.NewSource(seed))
	for i, rec := range rows {
		q := asText(rec[gpqaQuestionCol])
		correct := asText(rec[gpqaCorrectCol])
		opts := []string{
			asText(rec["Incorrect Answer 1"]),
			asText(rec["Incorrect Answer 2"]),
			asText(rec["Incorrect Answer 3"]),
			correct,
		}
		if q == "" || correct == "" {
			return nil, fmt.Errorf("gpqa: record %d is missing its question or correct answer", i)
		}
		rng.Shuffle(len(opts), func(a, b int) { opts[a], opts[b] = opts[b], opts[a] })
		pos := 0
		for j, v := range opts {
			if v == correct {
				pos = j
				break
			}
		}
		g.questions = append(g.questions, q)
		g.shuffled = append(g.shuffled, opts)
		g.letters = append(g.letters, string(rune('A'+pos)))
	}
	return g, nil
}

func (g *gpqaSuite) Type() string { return "gpqa" }
func (g *gpqaSuite) Len() int     { return len(g.questions) }

func (g *gpqaSuite) QuestionTextAt(i int) string { return g.questions[i] }

func (g *gpqaSuite) ExpectedAt(i int) string { return g.letters[i] }

func (g *gpqaSuite) PromptAt(i int) string {
	o := g.shuffled[i]
	return RenderTemplate(Templates["gpqa"], map[string]string{
		"Question": g.questions[i],
		"A":        o[0],
		"B":        o[1],
		"C":        o[2],
		"D":        o[3],
	})
}
