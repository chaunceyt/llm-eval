package grader

// Result is the outcome of grading one response.
type Result struct {
	// Correct reports whether the response matches the gold value.
	Correct bool
	// Answer is the extracted answer, when the strategy yields one.
	Answer string
	// Detail carries strategy-specific figures for the report.
	Detail map[string]any
}

// Grader scores one response against a gold value.
type Grader interface {
	// Type names the strategy (regex, llm, cli, exec).
	Type() string
	// Grade scores pred against gold.
	Grade(gold, pred string) Result
}

// Patterned is implemented by graders that expose the extraction pattern they
// apply, so it can be recorded in the report.
type Patterned interface {
	Pattern() string
}
