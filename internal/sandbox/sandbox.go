// Package sandbox runs untrusted child programs under a wall-clock timeout.
// On expiry it kills the whole process group, falling back to the direct
// child where group signals are not permitted. Resource caps are best effort:
// when set, they are applied by prefixing the command with prlimit, and are
// skipped silently when prlimit is unavailable.
package sandbox

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"syscall"
	"time"
)

// Options bounds one sandboxed execution. Zero-valued caps mean uncapped.
type Options struct {
	Timeout     time.Duration // wall clock; 0 means inherit the parent context only
	WorkDir     string
	Stdin       string
	Env         []string
	MemCapBytes int64 // address space, via prlimit --as
	CPUSec      int   // CPU seconds, via prlimit --cpu
	FSCapBytes  int64 // file size, via prlimit --fsize
}

// Result is the outcome of one sandboxed execution.
type Result struct {
	Stdout   []byte
	Stderr   []byte
	ExitCode int // -1 when terminated by signal
	TimedOut bool
	Duration time.Duration
}

// Run executes argv under the given bounds and reaps the outcome. An error is
// returned only when the command could not be started at all.
//
// Output is captured through files rather than pipes: pipes would make the
// wait block until every writer (including orphaned descendants) closes its
// end, which a signal-based bound cannot guarantee.
func Run(ctx context.Context, argv []string, opts Options) (Result, error) {
	var cancel context.CancelFunc
	if opts.Timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, opts.Timeout)
		defer cancel()
	}

	outFile, err := os.CreateTemp("", "lge-sbx-out-")
	if err != nil {
		return Result{}, fmt.Errorf("sandbox: %w", err)
	}
	defer os.Remove(outFile.Name())
	errFile, err := os.CreateTemp("", "lge-sbx-err-")
	if err != nil {
		outFile.Close()
		return Result{}, fmt.Errorf("sandbox: %w", err)
	}
	defer os.Remove(errFile.Name())

	argv = prefixCaps(argv, opts)
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Dir = opts.WorkDir
	if len(opts.Env) > 0 {
		cmd.Env = opts.Env
	}
	if opts.Stdin != "" {
		cmd.Stdin = strings.NewReader(opts.Stdin)
	}
	cmd.Stdout = outFile
	cmd.Stderr = errFile
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	start := time.Now()
	if err := cmd.Start(); err != nil {
		outFile.Close()
		errFile.Close()
		return Result{}, fmt.Errorf("sandbox start: %w", err)
	}
	pgid, err := syscall.Getpgid(cmd.Process.Pid)
	if err != nil {
		pgid = cmd.Process.Pid
	}
	done := make(chan struct{})
	go func() {
		select {
		case <-ctx.Done():
			if err := syscall.Kill(-pgid, syscall.SIGKILL); err != nil {
				_ = syscall.Kill(pgid, syscall.SIGKILL)
			}
		case <-done:
		}
	}()
	werr := cmd.Wait()
	close(done)

	outFile.Close()
	errFile.Close()
	outBytes, _ := os.ReadFile(outFile.Name())
	errBytes, _ := os.ReadFile(errFile.Name())

	res := Result{
		Stdout:   outBytes,
		Stderr:   errBytes,
		Duration: time.Since(start),
	}
	if ctx.Err() == context.DeadlineExceeded {
		res.TimedOut = true
	}
	if ee, ok := werr.(*exec.ExitError); ok {
		res.ExitCode = ee.ExitCode()
	} else if werr != nil {
		return res, werr
	}
	return res, nil
}

// prefixCaps folds the requested resource limits into a prlimit prefix. When
// nothing is set, or prlimit is missing, the command runs bare.
func prefixCaps(argv []string, opts Options) []string {
	if opts.MemCapBytes <= 0 && opts.CPUSec <= 0 && opts.FSCapBytes <= 0 {
		return argv
	}
	path, err := exec.LookPath("prlimit")
	if err != nil {
		return argv
	}
	var caps []string
	if opts.MemCapBytes > 0 {
		caps = append(caps, fmt.Sprintf("--as=%d", opts.MemCapBytes))
	}
	if opts.CPUSec > 0 {
		caps = append(caps, fmt.Sprintf("--cpu=%d", opts.CPUSec))
	}
	if opts.FSCapBytes > 0 {
		caps = append(caps, fmt.Sprintf("--fsize=%d", opts.FSCapBytes))
	}
	out := append([]string{path}, caps...)
	return append(out, argv...)
}
