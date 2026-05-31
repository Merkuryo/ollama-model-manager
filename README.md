# omm — Ollama Model Manager

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

A feature-rich CLI for managing, benchmarking, and comparing your locally
installed Ollama models — all from a single command.

## Features

- 📋 **`list`** — table of installed models with size, parameters, family, and age
- ⬇️ **`pull`** — live progress bar with download speed and ETA
- 🗑️ **`remove`** — safe removal with confirmation prompt
- ⚡ **`benchmark`** — tokens/sec, first-token latency, CPU%, peak RAM across N runs
- 🆚 **`compare`** — side-by-side response panels + speed table for two models
- 🎯 **`recommend`** — hardware-aware model suggestions filtered by RAM and use case
- 🩺 **`serve-check`** — API reachability, version, and currently loaded models

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) installed and running

## Installation

```bash
git clone https://github.com/youruser/ollama-model-manager
cd ollama-model-manager
pip install -r requirements.txt
```

## Usage

### List installed models

```bash
python omm.py list
```

```
         Installed Ollama Models
┌──────────────────────┬──────────┬────────────┬──────────┬──────────────────┐
│ Name                 │     Size │ Parameters │ Family   │ Modified         │
├──────────────────────┼──────────┼────────────┼──────────┼──────────────────┤
│ llama3.2             │  2.01 GB │ 3.2B       │ llama    │ 2024-01-14 18:22 │
│ mistral              │  4.11 GB │ 7.2B       │ mistral  │ 2024-01-10 09:05 │
│ codellama:7b         │  3.83 GB │ 6.7B       │ llama    │ 2024-01-08 14:33 │
└──────────────────────┴──────────┴────────────┴──────────┴──────────────────┘
Total: 3 model(s)
```

### Pull a model

```bash
python omm.py pull llama3.1:8b
python omm.py pull qwen2.5-coder:7b
```

```
Pulling llama3.1:8b…

  ⠹ pulling manifest                                          0:00:01
  ⠸ pulling 87048bcd1eca  ████████████████░░░░  2.3 GB/4.7 GB  12.4 MB/s  0:01:53
```

### Remove a model

```bash
python omm.py remove codellama:34b
python omm.py remove mistral --yes   # skip confirmation
```

### Benchmark a model

```bash
python omm.py benchmark llama3.2
python omm.py benchmark mistral --runs 5
python omm.py benchmark llama3.1:8b --prompt "Write a Python quicksort." --runs 3
```

```
╭─────────────────── Benchmark Configuration ───────────────────╮
│ Model:  llama3.2                                               │
│ Prompt: Explain the difference between TCP and UDP in 2 sent…  │
│ Runs:   3                                                      │
╰────────────────────────────────────────────────────────────────╯

       Benchmark Results — llama3.2
┌─────┬────────┬──────────┬────────┬───────────────┐
│ Run │ Tokens │ Time (s) │  Tok/s │ 1st Token (s) │
├─────┼────────┼──────────┼────────┼───────────────┤
│   1 │     82 │    5.214 │  15.73 │         0.312 │
│   2 │     79 │    5.098 │  15.50 │         0.298 │
│   3 │     85 │    5.341 │  15.92 │         0.305 │
└─────┴────────┴──────────┴────────┴───────────────┘

     Summary
┌───────────────┬────────┬────────┬────────┐
│ Metric        │    Avg │    Min │    Max │
├───────────────┼────────┼────────┼────────┤
│ Tokens/sec    │  15.72 │  15.50 │  15.92 │
│ Elapsed (s)   │  5.218 │  5.098 │  5.341 │
│ 1st Token (s) │  0.305 │  0.298 │  0.312 │
│ Peak CPU %    │  94.3% │      — │      — │
│ Peak RAM MB   │    892 │      — │      — │
└───────────────┴────────┴────────┴────────┘

Results saved → benchmarks/llama3.2_20240115_091233.json
```

### Compare two models

```bash
python omm.py compare llama3.2 mistral
python omm.py compare codellama:7b qwen2.5-coder:7b --prompt "Write a binary search in Python."
```

```
╭──────────── llama3.2 ─────────────╮  ╭──────────── mistral ──────────────╮
│                                   │  │                                   │
│ TCP (Transmission Control         │  │ TCP is a connection-oriented       │
│ Protocol) is a reliable,          │  │ protocol that guarantees delivery  │
│ connection-oriented protocol…     │  │ and ordering of packets…           │
│                                   │  │                                   │
╰───────────────────────────────────╯  ╰───────────────────────────────────╯

       Speed Comparison
┌───────────────┬──────────┬──────────┬──────────────┐
│ Metric        │ llama3.2 │  mistral │ Faster       │
├───────────────┼──────────┼──────────┼──────────────┤
│ Total time(s) │    5.214 │    6.882 │ llama3.2     │
│ Tokens/sec    │    15.73 │    12.41 │ llama3.2     │
│ 1st token (s) │    0.312 │    0.445 │ llama3.2     │
│ Approx.tokens │       82 │       98 │ —            │
└───────────────┴──────────┴──────────┴──────────────┘
```

### Get model recommendations

```bash
# Show all models sorted by size
python omm.py recommend

# Filter by available RAM
python omm.py recommend --ram-gb 8

# Filter by RAM and use case
python omm.py recommend --ram-gb 16 --use-case code
python omm.py recommend --ram-gb 6 --use-case chat
```

```
  Model Recommendations — RAM ≤ 8 GB — use case: code
┌──────────────────────┬────────┬────────┬───────────────┬──────────────────────────────────────────┐
│ Model                │ Params │    RAM │ Best For      │ Notes                                    │
├──────────────────────┼────────┼────────┼───────────────┼──────────────────────────────────────────┤
│ qwen2.5-coder:7b ✓   │   7.0B │ 4.2 GB │ code          │ State-of-the-art multilingual code model │
│ codellama:7b ✓       │   7.0B │ 3.8 GB │ code          │ Optimized for code generation            │
│ deepseek-coder:6.7b ✓│   6.7B │ 3.8 GB │ code          │ Excellent at algorithmic problems        │
│ llama3.1:8b          │   8.0B │ 4.7 GB │ chat,analysis │ Best balance of speed and quality        │
└──────────────────────┴────────┴────────┴───────────────┴──────────────────────────────────────────┘

Top pick: qwen2.5-coder:7b — State-of-the-art multilingual code model
Pull it with: omm pull qwen2.5-coder:7b
```

### Check server status

```bash
python omm.py serve-check
```

```
✓ Ollama is running — version 0.3.12

  Currently Loaded Models
┌──────────────────┬──────────┬────────┬──────────┐
│ Model            │     Size │   VRAM │ Expires  │
├──────────────────┼──────────┼────────┼──────────┤
│ llama3.2         │  2.01 GB │ 1.9 GB │ 10:45:22 │
└──────────────────┴──────────┴────────┴──────────┘

Installed models: 3 (total on disk: 9.95 GB)
```

## Benchmark JSON Output

Each benchmark run saves a JSON file to `benchmarks/MODEL_TIMESTAMP.json`:

```json
{
  "model": "llama3.2",
  "prompt": "Explain the difference between TCP and UDP in 2 sentences.",
  "runs": 3,
  "timestamp": "2024-01-15T09:12:33.441200",
  "results": [
    {
      "run": 1,
      "tokens": 82,
      "elapsed_s": 5.214,
      "tokens_per_sec": 15.73,
      "first_token_latency_s": 0.312,
      "response_preview": "TCP (Transmission Control Protocol) is a…"
    }
  ],
  "summary": {
    "avg_tokens_per_sec": 15.72,
    "min_tokens_per_sec": 15.50,
    "max_tokens_per_sec": 15.92,
    "avg_elapsed_s": 5.218,
    "avg_first_token_latency_s": 0.305,
    "peak_cpu_pct": 94.3,
    "peak_ram_mb": 892.0
  }
}
```

## Project Structure

```
ollama-model-manager/
├── omm.py              # All subcommands in one file
├── requirements.txt
├── benchmarks/         # JSON benchmark results (auto-created)
│   └── .gitkeep
└── .github/
    └── workflows/
        └── ci.yml      # Syntax check + subcommand registration test
```

## License

MIT
