# llm-eval

A command-line LLM evaluation harness. `llm-eval` sends benchmark prompts to one or more inference endpoints — any server speaking the OpenAI chat-completions protocol or the Anthropic Messages protocol — grades the responses, and reports accuracy with a Wilson score confidence interval, pass@k estimates, and per-case detail in JSON and HTML reports. Runs are resumable from interruption, and the code suites are graded by sandboxing the model's own test runs rather than by string matching.

## Features

- **Multi-protocol inference clients** for OpenAI-compatible (`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`) endpoints, with explicit or URL-based (`auto`) protocol selection
- **Multiple suites**: `aime`, `aime2025`, `aime2026`, `gsm8k`, `gpqa`, `humaneval`, `classeval`, and an `agentic` coding suite
- **Local dataset exports** in JSON array, JSONL, CSV, or Parquet form — no network access needed beyond the inference endpoints
- **Four grading strategies**: regex extraction, LLM judge, external CLI script, and sandboxed execution of the model's completed programs (the default for code suites)
- **Sandboxed code execution** with a wall-clock timeout enforced by killing the whole process group, plus best-effort CPU, address-space, and file-size caps via `prlimit`
- **Agentic episodes**: autonomous tool-use sessions in which the model edits a workspace repository with lint-only feedback, then faces a hidden test suite; per-episode transcripts (JSON + HTML) and automatic toolchain provisioning for Python (ruff/mypy) and TypeScript (tsc)
- **Statistical reporting**: accuracy with a 95% Wilson confidence interval, pass@k estimates with a failure breakdown under repeated sampling, and self-contained HTML reports alongside the JSON state
- **Resumable runs**: per-case state persists to JSON continuously; an interrupted run (SIGINT, exit code 130) continues where it stopped with `--resume`
- **Operational controls**: concurrent workers per server, retry with exponential backoff, per-request timeouts, shuffle seeds, repeated-sampling counts, and full decoding parameters (temperature, top-k, top-p, min-p, max-tokens, reasoning effort)

## Prerequisites

- **Go 1.27** or newer (the module has no external dependencies — standard library only)
- A reachable inference endpoint (OpenAI-compatible or Anthropic)
- Optional, for the exec grader's resource caps: `prlimit` (util-linux)
- Optional, for the agentic suite: Python 3 (plus ruff/mypy for Python episodes) and/or Node.js (for TypeScript episodes); `llm-eval` provisions missing tooling best-effort into its cache

## Installation

```sh
git clone <this-repo> llm-eval
cd llm-eval
make build          # or: go build -o llm-eval .
```

Produces the `llm-eval` binary in the repository root.

## Usage

### Run a suite

```sh
# GSM8K smoke run against a local llama-server (OpenAI-compatible)
./llm-eval -server http://localhost:8080/v1 -model llama \
    -dataset gsm8k -dataset-source testdata/gsm8k.jsonl

# AIME against an Anthropic endpoint (protocol auto-detected from the URL)
./llm-eval -server https://api.anthropic.com \
    -dataset aime -dataset-source testdata/aime.jsonl

# HumanEval, graded by sandboxing each completed program's own tests
./llm-eval -server http://localhost:8080 -dataset humaneval \
    -dataset-source testdata/humaneval.parquet \
    -grader-type exec -exec-timeout 60s

# Repeated sampling for pass@k (8 tasks per problem)
./llm-eval -server http://localhost:8080 -dataset gsm8k \
    -dataset-source testdata/gsm8k.jsonl -n_cases 8

# Agentic coding episodes, Python only, with transcripts
./llm-eval -server http://localhost:8080 -dataset agentic \
    -dataset-source testdata/agentic_smoke.jsonl \
    -agentic-lang python -agentic-max-turns 20 -agentic-transcripts transcripts/

# Resume an interrupted run
./llm-eval -server http://localhost:8080 -dataset gsm8k \
    -dataset-source testdata/gsm8k.jsonl -resume output/gsm8k_llama.json
```

State accumulates to `<output>/<suite>_<model>.json` (default directory `output/`), an HTML report lands next to it, and the summary prints to stdout as tasks complete.

### Offline smoke tests

The repository ships a canned-answer inference server (`testdata/stub`) that speaks both protocols on one port, including scripted tool-call sequences for agentic episodes:

```sh
STUB_PORT=8033 go run ./testdata/stub &
./llm-eval -server http://localhost:8033 -dataset gsm8k \
    -dataset-source testdata/gsm8k.jsonl
```

### Flags

| Flag | Default | Description |
| --- | --- | --- |
| `-server` | — (required) | Inference endpoint base URL; repeatable |
| `-server-name` | URL host | Display name matching a `-server`, repeatable in order |
| `-api-key` | env fallback | API key matching a `-server`, repeatable in order |
| `-provider` | `auto` | Wire protocol: `openai`, `anthropic`, or auto-detect from the URL |
| `-dataset` | — (required) | Suite: `aime`, `aime2025`, `aime2026`, `gsm8k`, `gpqa`, `humaneval`, `classeval`, or `agentic` |
| `-dataset-source` | — (required) | Local dataset export: JSON array, JSONL, CSV, or Parquet |
| `-output` | `output` | Directory for state JSON |
| `-resume` | — | State JSON from an earlier run to resume |
| `-grader-type` | `regex` | Grading strategy: `regex`, `llm`, `cli`, or `exec` (code suites default to `exec` when unset) |
| `-grader-script` | — | Script path for the `cli` grader |
| `-exec-interpreter` | `python3` | Interpreter that runs completed programs |
| `-exec-timeout` | `30s` | Per-test wall clock inside the sandbox |
| `-exec-cpu` | `0` | Per-test CPU-second cap via `prlimit` (0: uncapped) |
| `-exec-mem` | `0` | Per-test address-space cap in bytes via `prlimit` (0: uncapped) |
| `-exec-fs` | `0` | Per-test file-size cap in bytes via `prlimit` (0: uncapped) |
| `-judge-server` | first `-server` | Endpoint for the `llm` judge |
| `-grader-model` | `-model` | Judge model name |
| `-model` | `llama` | Model name to request |
| `-reasoning-effort` | — | Reasoning-effort hint forwarded when set |
| `-temperature` | unset | Sampling temperature |
| `-top-k` | `0` | Top-k (0: unset) |
| `-top-p` | unset | Nucleus sampling probability mass |
| `-min-p` | unset | Minimum token probability |
| `-max-tokens` | `0` | Maximum completion tokens (0: provider default) |
| `-retries` | `3` | Resends per request on transient failure |
| `-retry-delay` | `1s` | Initial retry backoff; doubles per attempt |
| `-timeout` | `0` (30m) | Per-request wall clock (0: default) |
| `-threads` | `1` | Concurrent workers per server |
| `-seed` | `0` | Shuffle seed |
| `-n_cases` | `0` | Tasks to run (0: one pass; a multiple of the suite size samples each problem that many times) |
| `-limit` | `0` | Restrict the task plan to the first NN problems of the suite (0: all) |
| `-agentic-lang` | — | Restrict the agentic suite to one language (`python`, `typescript`) |
| `-agentic-max-turns` | `50` | Maximum episode turns |
| `-agentic-max-tokens` | `0` | Maximum completion tokens per episode turn |
| `-agentic-context-limit` | `0` | Stop the episode once peak context exceeds this many tokens |
| `-agentic-timeout` | `90s` | Wall clock per lint or test invocation |
| `-agentic-python-bin` | — | Directory holding python/ruff/mypy (e.g. a venv's `bin`) |
| `-agentic-node` | — | Node binary override |
| `-agentic-transcripts` | — | Directory for per-episode transcripts (off by default) |
| `-verbose` | `false` | Print full expected/response per case |

## Configuration

There is no config file; configuration is entirely flags plus environment.

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | — | Used when no explicit `-api-key` is supplied for an OpenAI-protocol endpoint |
| `ANTHROPIC_API_KEY` | — | Used when no explicit `-api-key` is supplied for an Anthropic-protocol endpoint |
| `LLAMA_EVAL_CACHE` | `~/.cache/llm-eval` | Cache and provisioning root for agentic toolchains |
| `STUB_PORT` | — | Port for the bundled smoke-test stub server (development only) |

## Project Structure

```
main.go               CLI entry point: flags, run orchestration, reporting
internal/config       Provider/protocol resolution and sampling parameter types
internal/dataset      Suite definitions and local export loaders (JSON, JSONL, CSV, Parquet)
internal/provider     OpenAI- and Anthropic-protocol clients, retry/backoff, transport errors
internal/grader       Grading strategies: regex, llm judge, cli script, sandboxed exec
internal/sandbox      Process-group execution bounds (timeout kill, prlimit caps)
internal/state        Result accumulation, task planning, resume/serialization, Wilson CI
internal/run          Multi-server run loop and agentic episode wiring
internal/agentic      Episode driver, toolchain provisioning, lint/test execution, transcripts
internal/report       Console progress, statistical summaries, pass@k, HTML rendering
testdata/             Dataset fixtures for tests and smoke runs; stub inference server
results/              Sample run outputs (state JSON, HTML reports, transcripts)
Makefile              build / test / clean targets
```

## Development & Testing

```sh
make test             # or: go test ./...
make build            # rebuild the llm-eval binary
make clean            # remove the binary
```

Unit and end-to-end tests run against the local fixtures in `testdata/` and the stub server; no external services are required.

## License

No license file is included in this repository.
