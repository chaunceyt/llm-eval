// Command llm-eval runs an LLM evaluation suite. Prompts are sent to one
// or more inference endpoints speaking either the OpenAI chat-completions or
// the Anthropic Messages protocol, responses are graded, and accuracy with a
// confidence interval, pass@k estimates, and resumable JSON state are
// reported.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"llm-eval/internal/config"
	"llm-eval/internal/dataset"
	"llm-eval/internal/grader"
	"llm-eval/internal/provider"
	"llm-eval/internal/report"
	"llm-eval/internal/run"
	"llm-eval/internal/state"
)

var errCancelled = errors.New("cancelled")

type stringSlice []string

func (s *stringSlice) String() string { return strings.Join(*s, ", ") }
func (s *stringSlice) Set(v string) error {
	*s = append(*s, v)
	return nil
}

func main() {
	err := runMain()
	if errors.Is(err, errCancelled) {
		fmt.Fprintln(os.Stderr, "run cancelled; resume with --resume")
		os.Exit(130)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

type options struct {
	servers     stringSlice
	serverNames stringSlice
	apiKeys     stringSlice

	providerSel string
	datasetType string
	source      string
	output      string
	resumePath  string

	graderType     string
	graderExplicit bool
	graderScript   string
	judgeServer    string
	judgeModel     string

	exec    execOpts
	agentic agenticOpts

	model     string
	sampling  samplingOpts
	retries   int
	retryWait time.Duration
	timeout   time.Duration
	threads   int
	seed      int64
	nCases    int
	limit     int
	verbose   bool
}

// execOpts carries the sandbox bounds for the exec grader. Zero-valued caps
// leave the corresponding resource uncapped.
type execOpts struct {
	interpreter string
	timeout     time.Duration
	cpu         time.Duration
	mem         int64
	fs          int64
}

// agenticOpts bounds the agentic suite's episode execution. Zero values take
// the episode driver's and the toolchain resolver's defaults.
type agenticOpts struct {
	lang         string
	maxTurns     int
	maxTokens    int
	contextLimit int
	timeout      time.Duration
	pythonBin    string
	node         string
	transcripts  string
}

// samplingOpts carries decoding flags; 0 marks unset integer options and -1
// marks unset probability/temperature options.
type samplingOpts struct {
	temperature     float64
	topK            int
	topP            float64
	minP            float64
	maxTokens       int
	reasoningEffort string
}

func parseFlags() options {
	var o options

	flag.Var(&o.servers, "server", "inference endpoint base URL, repeatable")
	flag.Var(&o.serverNames, "server-name", "display name matching a --server, repeatable in order")
	flag.Var(&o.apiKeys, "api-key", "API key matching a --server, repeatable in order")
	flag.StringVar(&o.providerSel, "provider", "auto", "wire protocol: openai, anthropic, or auto-detect from the URL")
	flag.StringVar(&o.datasetType, "dataset", "", "suite: aime, aime2025, aime2026, gsm8k, gpqa, humaneval, classeval, or agentic")
	flag.StringVar(&o.source, "dataset-source", "", "local dataset export: JSON array, JSONL, CSV, or Parquet")
	flag.StringVar(&o.output, "output", "output", "directory for state JSON")
	flag.StringVar(&o.resumePath, "resume", "", "state JSON from an earlier run to resume")
	flag.StringVar(&o.graderType, "grader-type", "regex", "grader strategy: regex, llm, cli, or exec (code suites default to exec)")
	flag.StringVar(&o.graderScript, "grader-script", "", "script path for the cli grader")
	flag.StringVar(&o.exec.interpreter, "exec-interpreter", "python3", "interpreter that runs completed programs")
	flag.DurationVar(&o.exec.timeout, "exec-timeout", 30*time.Second, "per-test wall clock inside the sandbox")
	flag.DurationVar(&o.exec.cpu, "exec-cpu", 0, "per-test CPU-second cap, best effort via prlimit (0: uncapped)")
	flag.Int64Var(&o.exec.mem, "exec-mem", 0, "per-test address-space cap in bytes, best effort via prlimit (0: uncapped)")
	flag.Int64Var(&o.exec.fs, "exec-fs", 0, "per-test file-size cap in bytes, best effort via prlimit (0: uncapped)")
	flag.StringVar(&o.judgeServer, "judge-server", "", "endpoint for the llm judge (defaults to the first --server)")
	flag.StringVar(&o.judgeModel, "grader-model", "", "judge model name (defaults to --model)")
	flag.StringVar(&o.model, "model", "", "model name to request")
	flag.StringVar(&o.sampling.reasoningEffort, "reasoning-effort", "", "reasoning effort hint forwarded when set")
	flag.Float64Var(&o.sampling.temperature, "temperature", -1, "sampling temperature (unset by default)")
	flag.IntVar(&o.sampling.topK, "top-k", 0, "top-k (0: unset)")
	flag.Float64Var(&o.sampling.topP, "top-p", -1, "nucleus sampling probability mass (unset by default)")
	flag.Float64Var(&o.sampling.minP, "min-p", -1, "minimum token probability (unset by default)")
	flag.IntVar(&o.sampling.maxTokens, "max-tokens", 0, "maximum completion tokens (0: provider default)")
	flag.IntVar(&o.retries, "retries", 3, "resends per request on transient failure")
	flag.DurationVar(&o.retryWait, "retry-delay", time.Second, "initial retry backoff; it doubles per attempt")
	flag.DurationVar(&o.timeout, "timeout", 0, "per-request wall clock (0: default 30m)")
	flag.IntVar(&o.threads, "threads", 1, "concurrent workers per server (1: serial; raise for parallel endpoints)")
	flag.Int64Var(&o.seed, "seed", 0, "shuffle seed")
	flag.IntVar(&o.nCases, "n_cases", 0, "tasks to run (0: one pass over the suite; a multiple of the suite size samples each problem that many times)")
	flag.IntVar(&o.limit, "limit", 0, "restrict the task plan to the first NN problems of the suite (0: all)")
	flag.StringVar(&o.agentic.lang, "agentic-lang", "", "agentic: restrict the suite to one language (python, typescript)")
	flag.IntVar(&o.agentic.maxTurns, "agentic-max-turns", 50, "agentic: maximum episode turns")
	flag.IntVar(&o.agentic.maxTokens, "agentic-max-tokens", 0, "agentic: maximum completion tokens per episode turn (0: provider default)")
	flag.IntVar(&o.agentic.contextLimit, "agentic-context-limit", 0, "agentic: stop the episode once peak context exceeds this many tokens (0: unset)")
	flag.DurationVar(&o.agentic.timeout, "agentic-timeout", 90*time.Second, "agentic: wall clock per lint or test invocation")
	flag.StringVar(&o.agentic.pythonBin, "agentic-python-bin", "", "agentic: directory holding python/ruff/mypy, as a venv's bin directory")
	flag.StringVar(&o.agentic.node, "agentic-node", "", "agentic: node binary override")
	flag.StringVar(&o.agentic.transcripts, "agentic-transcripts", "", "agentic: directory for per-episode transcripts (off by default)")
	flag.BoolVar(&o.verbose, "verbose", false, "print full expected/response per case")

	flag.Parse()
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "grader-type" {
			o.graderExplicit = true
		}
	})
	return o
}

func runMain() error {
	o := parseFlags()
	if len(o.servers) == 0 {
		return errors.New("at least one --server is required")
	}
	if o.datasetType == "" || o.source == "" {
		return errors.New("--dataset and --dataset-source are required")
	}
	if o.limit < 0 {
		return errors.New("--limit must be non-negative")
	}

	proto, err := config.ParseProvider(o.providerSel)
	if err != nil {
		return err
	}

	var ds dataset.Dataset
	switch o.datasetType {
	case "aime":
		ds, err = dataset.NewAime(o.source)
	case "aime2025":
		ds, err = dataset.NewAime2025(o.source)
	case "aime2026":
		ds, err = dataset.NewAime2026(o.source)
	case "gsm8k":
		ds, err = dataset.NewGsm8k(o.source)
	case "gpqa":
		ds, err = dataset.NewGpqa(o.source, o.seed)
	case "humaneval":
		ds, err = dataset.NewHumanEval(o.source)
	case "classeval":
		ds, err = dataset.NewClassEval(o.source)
	case "agentic":
		ds, err = dataset.NewAgentic(o.source, o.agentic.lang)
	default:
		return fmt.Errorf("unknown dataset %q (want aime, aime2025, aime2026, gsm8k, gpqa, humaneval, classeval, or agentic)", o.datasetType)
	}
	if err != nil {
		return err
	}

	sampling, samplingMap := buildSampling(o.sampling)

	// Code suites grade by executing their own tests; fall back to exec unless
	// the operator chose a strategy explicitly.
	if !o.graderExplicit && (o.datasetType == "humaneval" || o.datasetType == "classeval") {
		o.graderType = "exec"
	}

	// Agentic tasks grade themselves from their hidden test outcomes; no
	// response grader exists for them.
	var gd grader.Grader
	if o.datasetType != "agentic" {
		gd, err = buildGrader(o, proto, ds.Type())
		if err != nil {
			return err
		}
	}

	runners, err := buildServers(o, proto)
	if err != nil {
		return err
	}

	effModel := o.model
	if effModel == "" {
		effModel = "llama"
	}

	var st *state.State
	if o.resumePath != "" {
		st, err = state.Load(o.resumePath, ds.Type(), effModel, samplingMap)
		if err != nil {
			return fmt.Errorf("resume: %w", err)
		}
	} else {
		if err := os.MkdirAll(o.output, 0o755); err != nil {
			return fmt.Errorf("create output directory: %w", err)
		}
		st = state.New(ds.Type(), effModel, outFile(o.output, ds.Type(), effModel), samplingMap)
	}

	// A positive limit shrinks the planning universe to the first NN
	// problems; values at or above the suite size leave the plan untouched.
	planSize := ds.Len()
	if o.limit > 0 && o.limit < planSize {
		planSize = o.limit
	}
	tasks := run.SetupTasks(ds.Type(), planSize, o.nCases, o.seed)
	if o.resumePath != "" && len(st.Tasks) != len(tasks) {
		fmt.Fprintf(os.Stderr, "warning: resumed plan holds %d tasks, current plan has %d; continuing with the current plan\n", len(st.Tasks), len(tasks))
	}
	st.SetTasks(tasks)

	rr := run.Runner{
		Servers:    runners,
		Model:      o.model,
		Sampling:   sampling,
		Retries:    o.retries,
		RetryDelay: o.retryWait,
		Grader:     gd,
		Verbose:    o.verbose,
		Agentic: run.AgenticConfig{
			MaxTurns:     o.agentic.maxTurns,
			MaxTokens:    o.agentic.maxTokens,
			ContextLimit: o.agentic.contextLimit,
			Timeout:      o.agentic.timeout,
			PythonBin:    o.agentic.pythonBin,
			Node:         o.agentic.node,
			Transcripts:  o.agentic.transcripts,
		},
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	// Agentic cases carry their verdict cause in the answer column, as the code
	// suites do.
	isCode := o.datasetType == "humaneval" || o.datasetType == "classeval" || o.datasetType == "agentic"
	if err := rr.Evaluate(ctx, st, ds, isCode); err != nil {
		return err
	}
	if maxSamples(tasks) >= 2 {
		for _, line := range report.PassAtK(st) {
			fmt.Println(line)
		}
	}
	if err := writeHTMLReport(st, ds); err != nil {
		fmt.Fprintf(os.Stderr, "warning: HTML report: %v\n", err)
	}
	if ctx.Err() != nil {
		return errCancelled
	}
	return nil
}

func writeHTMLReport(st *state.State, ds dataset.Dataset) error {
	fill := func(i int) (string, string, string) {
		return ds.PromptAt(i), ds.ExpectedAt(i), ds.QuestionTextAt(i)
	}
	path := strings.TrimSuffix(st.OutputFile, ".json") + ".html"
	return report.WriteHTML(st, fill, path)
}

func buildSampling(s samplingOpts) (config.SamplingConfig, map[string]any) {
	var sc config.SamplingConfig
	m := map[string]any{}
	if s.temperature >= 0 {
		sc.Temperature = config.FloatPtr(s.temperature)
		m["temperature"] = s.temperature
	}
	if s.topK > 0 {
		sc.TopK = config.IntPtr(s.topK)
		m["top_k"] = s.topK
	}
	if s.topP >= 0 {
		sc.TopP = config.FloatPtr(s.topP)
		m["top_p"] = s.topP
	}
	if s.minP >= 0 {
		sc.MinP = config.FloatPtr(s.minP)
		m["min_p"] = s.minP
	}
	if s.maxTokens > 0 {
		sc.MaxTokens = config.IntPtr(s.maxTokens)
		m["max_tokens"] = s.maxTokens
	}
	if s.reasoningEffort != "" {
		sc.ReasoningEffort = config.StrPtr(s.reasoningEffort)
		m["reasoning_effort"] = s.reasoningEffort
	}
	return sc, m
}

func buildGrader(o options, proto config.Provider, suiteType string) (grader.Grader, error) {
	switch o.graderType {
	case "regex":
		g := grader.NewRegex(suiteType)
		if g.Pattern() == "" {
			return nil, fmt.Errorf("suite %q has no regex pattern; use --grader-type exec or llm", suiteType)
		}
		return g, nil
	case "llm":
		endpoint := o.judgeServer
		if endpoint == "" {
			endpoint = o.servers[0]
		}
		p, err := judgeProvider(endpoint, o, proto)
		if err != nil {
			return nil, err
		}
		model := o.judgeModel
		if model == "" {
			model = o.model
		}
		if model == "" {
			model = "llama"
		}
		return grader.NewLLM(p, model, suiteType, o.retries, o.retryWait), nil
	case "cli":
		if o.graderScript == "" {
			return nil, errors.New("--grader-type cli requires --grader-script")
		}
		return grader.NewCLI(o.graderScript), nil
	case "exec":
		if suiteType != "humaneval" && suiteType != "classeval" {
			return nil, fmt.Errorf("the exec grader requires a code suite (humaneval, classeval)")
		}
		return grader.NewExec(o.exec.interpreter, o.exec.timeout, int(o.exec.cpu.Seconds()), o.exec.mem, o.exec.fs), nil
	default:
		return nil, fmt.Errorf("unknown grader %q (want regex, llm, cli, or exec)", o.graderType)
	}
}

func judgeProvider(endpoint string, o options, proto config.Provider) (provider.ChatProvider, error) {
	cfg := config.ServerConfig{
		URL:       endpoint,
		Name:      "judge",
		Provider:  proto,
		APIKey:    apiKeyFor(endpoint, proto),
		TimeoutMS: int(o.timeout.Seconds() * 1000),
	}
	return provider.Build(cfg)
}

func buildServers(o options, proto config.Provider) ([]run.ServerRunner, error) {
	out := make([]run.ServerRunner, 0, len(o.servers))
	for i, u := range o.servers {
		name := ""
		if i < len(o.serverNames) {
			name = o.serverNames[i]
		}
		if name == "" {
			name = defaultName(u)
		}
		key := ""
		if i < len(o.apiKeys) {
			key = o.apiKeys[i]
		}
		cfg := config.ServerConfig{
			URL:       u,
			Name:      name,
			Provider:  proto,
			APIKey:    key,
			TimeoutMS: int(o.timeout.Seconds() * 1000),
		}
		p, err := provider.Build(cfg)
		if err != nil {
			return nil, fmt.Errorf("server %s: %w", name, err)
		}
		out = append(out, run.ServerRunner{Name: name, Provider: p, Threads: o.threads})
	}
	return out, nil
}

// apiKeyFor consults the environment when no explicit key was supplied.
func apiKeyFor(endpoint string, proto config.Provider) string {
	cfg := config.ServerConfig{URL: endpoint, Provider: proto}
	eff, err := cfg.EffectiveProvider()
	if err != nil {
		return ""
	}
	if eff == config.ProviderAnthropic {
		return os.Getenv("ANTHROPIC_API_KEY")
	}
	return os.Getenv("OPENAI_API_KEY")
}

func defaultName(u string) string {
	parsed, err := url.Parse(u)
	if err != nil || parsed.Host == "" {
		return u
	}
	return parsed.Host
}

func outFile(dir, suiteType, model string) string {
	safe := strings.NewReplacer("/", "_", "\\", "_", " ", "_").Replace(model)
	return filepath.Join(dir, fmt.Sprintf("%s_%s.json", suiteType, safe))
}

// maxSamples reports the largest number of tasks any problem receives in the
// plan.
func maxSamples(tasks []state.TaskRef) int {
	per := map[int]int{}
	for _, t := range tasks {
		per[t.ProblemIdx]++
	}
	m := 0
	for _, v := range per {
		if v > m {
			m = v
		}
	}
	return m
}
