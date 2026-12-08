package provider

import (
	"context"
	"errors"
	"log"
	"os"
	"time"
)

var stdlog = log.New(os.Stderr, "", 0)

// CompleteWithRetry drives one completion, resending on transient failures.
//
// The wait before each resend doubles, starting at delay. A fatal client error
// stops immediately. Once every resend has been spent, a ServerError carries
// the last reason and the attempt count.
func CompleteWithRetry(
	ctx context.Context,
	p ChatProvider,
	req ChatRequest,
	retries int,
	delay time.Duration,
) (*Completion, error) {
	var reason string
	attempts := 0
	for attempt := 0; attempt <= retries; attempt++ {
		if attempt > 0 {
			wait := delay << (attempt - 1)
			stdlog.Printf("  [%s] %s; retry %d/%d in %ds", p.Name(), reason, attempt, retries, int(wait.Seconds()))
			if !sleepCtx(ctx, wait) {
				return nil, ctx.Err()
			}
		}
		attempts++
		completion, err := CompleteOnce(ctx, p, req)
		if err == nil {
			return completion, nil
		}
		var reqErr *RequestError
		if !errors.As(err, &reqErr) {
			// Unknown failure shape: report and stop rather than guess.
			return nil, &ServerError{Reason: err.Error(), Attempts: attempts}
		}
		reason = reqErr.Error()
		if reqErr.Kind == ErrFatal {
			break
		}
	}
	return nil, &ServerError{Reason: reason, Attempts: attempts}
}

// CompleteOnce performs a single, unretied completion. Implementations return
// *RequestError with the appropriate Kind for any failure.
func CompleteOnce(ctx context.Context, p ChatProvider, req ChatRequest) (*Completion, error) {
	return p.Complete(ctx, req)
}

// sleepCtx waits for d or until ctx is cancelled, reporting whether the full
// wait elapsed.
func sleepCtx(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}
