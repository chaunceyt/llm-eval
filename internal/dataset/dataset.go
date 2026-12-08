package dataset

import (
	"regexp"
	"strconv"
)

// Dataset is the surface the run loop consumes: how many questions there are,
// and how to render each one's prompt, gold value, and short question text.
// Loaders keep their own record representations behind this interface.
type Dataset interface {
	// Type is the suite key (aime, gsm8k, ...).
	Type() string
	// Len is the number of questions.
	Len() int
	// PromptAt renders the model-facing prompt for question i.
	PromptAt(i int) string
	// ExpectedAt is the gold value used to grade question i.
	ExpectedAt(i int) string
	// QuestionTextAt is a short question descriptor for display.
	QuestionTextAt(i int) string
}

// leadingDigits matches a run of digits from the start of a string.
var leadingDigits = regexp.MustCompile(`^\d+`)

// normalizeNumber reduces an answer to its leading numeric run, or "" when the
// answer does not begin with digits.
func normalizeNumber(s string) string {
	m := leadingDigits.FindString(s)
	if m == "" {
		return ""
	}
	return m
}

// expectedAnswer renders the gold value for a question's answer field. When
// normalize is true the value is reduced to its leading numeric run; numbers
// always pass through their decimal form.
func expectedAnswer(raw any, normalize bool) string {
	switch v := raw.(type) {
	case nil:
		return ""
	case float64:
		return strconv.FormatInt(int64(v), 10)
	case int:
		return strconv.Itoa(v)
	case int64:
		return strconv.FormatInt(v, 10)
	case string:
		if normalize {
			if n := normalizeNumber(v); n != "" {
				return n
			}
		}
		return v
	default:
		return asText(raw)
	}
}

// asText renders a scalar or line-list field as text. Some exports carry a
// field as a list of lines rather than a single blob.
func asText(v any) string {
	switch t := v.(type) {
	case nil:
		return ""
	case string:
		return t
	case []any:
		parts := make([]string, 0, len(t))
		for _, e := range t {
			parts = append(parts, asText(e))
		}
		return joinStrings(parts, "\n")
	case float64:
		return strconv.FormatFloat(t, 'f', -1, 64)
	default:
		return ""
	}
}

func joinStrings(parts []string, sep string) string {
	if len(parts) == 0 {
		return ""
	}
	out := parts[0]
	for _, p := range parts[1:] {
		out += sep + p
	}
	return out
}
