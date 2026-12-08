package sandbox

import (
	"context"
	"strings"
	"testing"
	"time"
)

func TestRunCapturesOutputAndExitCode(t *testing.T) {
	res, err := Run(context.Background(), []string{"sh", "-c", "echo out-line; echo err-line >&2; exit 3"}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if res.ExitCode != 3 {
		t.Errorf("exit code %d, want 3", res.ExitCode)
	}
	if !strings.Contains(string(res.Stdout), "out-line") {
		t.Errorf("stdout %q lacks out-line", res.Stdout)
	}
	if !strings.Contains(string(res.Stderr), "err-line") {
		t.Errorf("stderr %q lacks err-line", res.Stderr)
	}
}

func TestRunStdin(t *testing.T) {
	res, err := Run(context.Background(), []string{"sh", "-c", "cat"}, Options{Stdin: "ping"})
	if err != nil {
		t.Fatal(err)
	}
	if res.ExitCode != 0 || string(res.Stdout) != "ping" {
		t.Errorf("exit %d stdout %q, want 0 / ping", res.ExitCode, res.Stdout)
	}
}

func TestRunTimeout(t *testing.T) {
	start := time.Now()
	res, err := Run(context.Background(), []string{"sh", "-c", "sleep 5"}, Options{Timeout: 400 * time.Millisecond})
	elapsed := time.Since(start)
	if err != nil {
		t.Fatal(err)
	}
	if !res.TimedOut {
		t.Error("TimedOut not set")
	}
	if elapsed > 2*time.Second {
		t.Errorf("timed-out run took %v; group kill did not bound it", elapsed)
	}
}
