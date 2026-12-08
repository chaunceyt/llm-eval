package provider

import "encoding/json"

// decodeBody parses a JSON body into a generic object.
func decodeBody(body []byte) (map[string]any, error) {
	var out map[string]any
	if err := json.Unmarshal(body, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func asMap(v any) map[string]any {
	m, _ := v.(map[string]any)
	return m
}

func asList(v any) []any {
	l, _ := v.([]any)
	return l
}

func asString(v any) string {
	s, _ := v.(string)
	return s
}

func asInt(v any) int {
	switch n := v.(type) {
	case float64:
		return int(n)
	case int:
		return n
	case int64:
		return int(n)
	}
	return 0
}

func asFloat(v any) float64 {
	switch n := v.(type) {
	case float64:
		return n
	case int:
		return float64(n)
	case int64:
		return float64(n)
	}
	return 0
}

// field returns a nested value, following keys in order. Missing steps yield nil.
func field(root map[string]any, keys ...string) any {
	cur := any(root)
	for _, k := range keys {
		cur = asMap(cur)[k]
		if cur == nil {
			return nil
		}
	}
	return cur
}

// argumentsString normalizes a tool-call argument value — which arrives as a
// JSON string from one server and as an already-decoded object from another —
// into its JSON string form. Missing arguments normalize to "{}".
func argumentsString(v any) string {
	switch a := v.(type) {
	case nil:
		return "{}"
	case string:
		if a == "" {
			return "{}"
		}
		return a
	default:
		b, err := json.Marshal(v)
		if err != nil {
			return "{}"
		}
		return string(b)
	}
}

// parseToolCallList folds decoded tool invocations of either wire shape into
// the neutral form, normalizing arguments to JSON strings.
func parseToolCallList(in []any) []ToolCall {
	out := make([]ToolCall, 0, len(in))
	for _, item := range in {
		m := asMap(item)
		fn := asMap(m["function"])
		out = append(out, ToolCall{
			ID:   asString(m["id"]),
			Type: asString(m["type"]),
			Function: ToolFunction{
				Name:      asString(fn["name"]),
				Arguments: argumentsString(fn["arguments"]),
			},
		})
	}
	return out
}
