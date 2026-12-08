package provider

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// A real client timeout must classify fatal: the wrapped error from net/http
// has to unwrap back to context.DeadlineExceeded.
func TestClassifyTransportClientTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(300 * time.Millisecond)
	}))
	defer srv.Close()

	client := &http.Client{Timeout: 50 * time.Millisecond}
	req, err := http.NewRequest(http.MethodGet, srv.URL, nil)
	if err != nil {
		t.Fatal(err)
	}
	_, err = client.Do(req)
	if err == nil {
		t.Fatal("expected a timeout")
	}
	if got := ClassifyTransport(err); got != ErrFatal {
		t.Fatalf("client timeout classified %v, want ErrFatal (err: %v)", got, err)
	}
}

func TestClassifyTransportChains(t *testing.T) {
	cases := []struct {
		err  error
		want ErrorKind
	}{
		{fmt.Errorf("dial tcp: %w", context.DeadlineExceeded), ErrFatal},
		{context.DeadlineExceeded, ErrFatal},
		{fmt.Errorf("read tcp: %w", context.Canceled), ErrFatal},
		{fmt.Errorf("read tcp: EOF"), ErrTransient},
	}
	for i, c := range cases {
		if got := ClassifyTransport(c.err); got != c.want {
			t.Errorf("case %d: classified %v, want %v (err: %v)", i, got, c.want, c.err)
		}
	}
}
