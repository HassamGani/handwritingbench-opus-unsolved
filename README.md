# Claude Opus 5.5 (low effort) on HandWritingBench's unsolved letters

[HandWritingBench](BENCHMARK.md) has a computer-use agent handwrite one letter with the mouse on a browser canvas; a per-alphabet CNN reads the drawing.

`subsets/unsolved-v0.4.2.jsonl` holds 3,084 letters from bench 0.4.2 that none of the five leaderboard models (Claude Haiku 5.5, Qwen3.8 Flash, DeepSeek V4.1 Flash, Gemini 3.1 Flash-Lite, GPT-6 Luna) drew correctly in any of 3 trials. It also leaves out 187 letters that Opus 5.5 or Fable 5.2 at medium effort had already solved in an earlier lite-split run.

## Result

Opus 5.5 at low effort, one trial per letter: **609 / 3,084 correct (19.7% ± 0.7%)**.

| | |
|---|---|
| Alphabets with at least one letter solved | 133 / 137 |
| Scorer confidence on correct letters | median p = 0.96 (372 of 609 at p ≥ 0.9) |
| Errors / invalid drawings / untrusted input | 0 / 0 / 0 |
| Clicked Done | 3,084 / 3,084 |
| Wall time per trial | mean 5.4 s, median 5.2 s |
| Turns / tool calls / strokes per trial | 1.03 / 2.9 / 1.87 |
| Screenshots | 3,169 (the initial one per trial, plus 85) |

| Alphabet | Solved |
|---|---|
| japanese | 26 / 26 |
| brahmi | 16 / 28 |
| cherokee | 15 / 50 |
| deseret | 14 / 45 |
| shavian | 14 / 34 |
| old-hungarian | 11 / 64 |
| tifinagh | 11 / 14 |
| armenian | 10 / 47 |
| glagolitic | 10 / 30 |
| masaram-gondi | 10 / 24 |

All alphabets: [`per_alphabet.csv`](results/claude-opus-5-5-low-cli-unsolved/per_alphabet.csv). Rescoring every trial from its raw strokes reproduces all 3,084 scores.

## Setup

- **Agent:** `claude_cli` (`src/hwbench/agents/claude_cli.py`, `cli_bridge.py`). It runs headless Claude Code 2.1.337 (`claude -p`) on a subscription login, with an MCP server exposing the canvas tools: screenshot, mouse move/down/up, click, `left_click_drag` along a list of points, key and type.
- **Settings:** `--effort low` with Claude Code's default thinking. The leaderboard models ran with thinking off.
- **Drag tool:** the leaderboard's `chat` and `openai` adapters also drag along a path. The `claude` adapter (Haiku) drags start-to-end only.

## Reproduce

```bash
uv sync
```

```bash
uv run playwright install --with-deps chromium
```

```bash
uv run hwbench run claude_cli --model claude-opus-5-5 --effort low --tasks subsets/unsolved-v0.4.2.jsonl --trials 1 --out runs/opus-low-unsolved
```

That runs about 4.5 hours in one process. To parallelize, split with `--alphabet a,b,c` into separate `--out` dirs, then:

```bash
uv run python scripts/merge_runs.py runs/opus-low-unsolved runs/opus-low-unsolved/w*
```

## The run

6 December 2026, 4-core / 16 GB Linux container, 46 minutes end to end.

- **Workers:** the alphabets were split into 24 groups (`orchestration/groups.txt`), pulled from a queue by 7 worker slots (`orchestration/slot.sh`), each writing its own `wNN` directory.
- **Stopped groups:** w07–w09 were stopped and resumed once while I tuned the worker count. Their logs show the Playwright stack traces from that.
- **The tail:** the last 189 letters of w22/w23 were spread over w24–w29 with `--only <task ids>` (`orchestration/tail_plan.tsv`).
- **Coverage:** every task id appears exactly once across the 30 worker directories.
- **Errors and limits:** no errors, no usage-limit waits.

## Files

```
results/claude-opus-5-5-low-cli-unsolved/
  summary.json        merged summary
  trials.jsonl        one scored result per trial
  strokes.jsonl       raw strokes per trial (enough to rescore)
  per_alphabet.csv
  trials/<task>__0/   actions.json (timed mouse trace), strokes.json, result.json, canvas.png
  logs/wNN.log        one line per trial
  workers/            per-worker summary.json
  orchestration/      queue, slot and status scripts, tail plan
```

Benchmark docs and leaderboard: [`BENCHMARK.md`](BENCHMARK.md), [`docs/`](docs/). MIT license.
