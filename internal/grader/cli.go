package grader

import (
	"context"
	"os/exec"
	"time"
)

// CLIGrader delegates scoring to an external script, which exits 0 on a match.
type CLIGrader struct {
	script string
}

// NewCLI builds a CLI grader around the given script path.
func NewCLI(script string) *CLIGrader {
	return &CLIGrader{script: script}
}

func (g *CLIGrader) Type() string { return "cli" }

var cliTimeout = 30 * time.Second

func (g *CLIGrader) Grade(gold, pred string) Result {
	ctx, cancel := context.WithTimeout(context.Background(), cliTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, g.script, "--answer", pred, "--expected", gold)
	err := cmd.Run()
	if err != nil {
		return Result{Correct: false}
	}
	return Result{Correct: true, Answer: pred}
}
