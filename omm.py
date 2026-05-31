#!/usr/bin/env python3
"""
omm — Ollama Model Manager

A comprehensive CLI for listing, pulling, benchmarking, and comparing
locally available Ollama models.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
import ollama
import psutil
from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TransferSpeedColumn,
)
from rich.table import Table
from rich.text import Text

console = Console()
BENCHMARKS_DIR = Path(__file__).parent / "benchmarks"

# ──────────────────────────────────────────────────────────────────────────────
# Built-in model knowledge base
# ──────────────────────────────────────────────────────────────────────────────

_MODELS_DB: list[dict] = [
    {
        "name": "llama3.2",
        "params_b": 3.0,
        "ram_gb": 2.0,
        "family": "llama",
        "use_cases": ["chat", "analysis"],
        "notes": "Fast, efficient general-purpose model. Great starting point.",
    },
    {
        "name": "llama3.2:1b",
        "params_b": 1.0,
        "ram_gb": 1.3,
        "family": "llama",
        "use_cases": ["chat"],
        "notes": "Ultra-lightweight. Runs on minimal hardware (Raspberry Pi viable).",
    },
    {
        "name": "llama3.1:8b",
        "params_b": 8.0,
        "ram_gb": 4.7,
        "family": "llama",
        "use_cases": ["chat", "analysis", "code"],
        "notes": "Best balance of speed and quality. Strong reasoning.",
    },
    {
        "name": "llama3.1:70b",
        "params_b": 70.0,
        "ram_gb": 40.0,
        "family": "llama",
        "use_cases": ["chat", "analysis", "code"],
        "notes": "Near-GPT-4 quality. Requires high-end workstation or server.",
    },
    {
        "name": "codellama:7b",
        "params_b": 7.0,
        "ram_gb": 3.8,
        "family": "codellama",
        "use_cases": ["code"],
        "notes": "Optimized for code generation, completion, and explanation.",
    },
    {
        "name": "codellama:34b",
        "params_b": 34.0,
        "ram_gb": 19.0,
        "family": "codellama",
        "use_cases": ["code"],
        "notes": "Best open-source code model for complex multi-file tasks.",
    },
    {
        "name": "mistral",
        "params_b": 7.0,
        "ram_gb": 4.1,
        "family": "mistral",
        "use_cases": ["chat", "analysis"],
        "notes": "Excellent instruction-following. Fast inference, low memory.",
    },
    {
        "name": "phi3",
        "params_b": 3.8,
        "ram_gb": 2.3,
        "family": "phi",
        "use_cases": ["chat", "analysis"],
        "notes": "Microsoft compact model with strong reasoning per parameter.",
    },
    {
        "name": "qwen2.5-coder:7b",
        "params_b": 7.0,
        "ram_gb": 4.2,
        "family": "qwen",
        "use_cases": ["code"],
        "notes": "State-of-the-art multilingual code model (Python, JS, Go, Rust…).",
    },
    {
        "name": "deepseek-coder:6.7b",
        "params_b": 6.7,
        "ram_gb": 3.8,
        "family": "deepseek",
        "use_cases": ["code"],
        "notes": "Excellent at algorithmic problems and code review tasks.",
    },
    {
        "name": "nomic-embed-text",
        "params_b": 0.137,
        "ram_gb": 0.274,
        "family": "nomic",
        "use_cases": ["analysis"],
        "notes": "Text embedding model — not for chat/code generation.",
    },
]

_DEFAULT_PROMPT = "Explain the difference between TCP and UDP in 2 sentences."


# ──────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────────

def _check_ollama() -> None:
    """Exit with a helpful message if Ollama is not reachable."""
    try:
        ollama.list()
    except Exception:
        console.print(
            "[bold red]Error:[/] Cannot connect to Ollama at localhost:11434.\n"
            "Start it with: [bold]ollama serve[/]"
        )
        sys.exit(1)


def _fmt_bytes(size_bytes: int) -> str:
    """Format a byte count as a human-readable GB or MB string."""
    gb = size_bytes / (1024 ** 3)
    if gb >= 0.1:
        return f"{gb:.2f} GB"
    return f"{size_bytes / (1024 ** 2):.0f} MB"


def _count_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token (GPT-style heuristic)."""
    return max(1, len(text) // 4)


def _extract_chat_content(chunk: object) -> str:
    """Extract text content from an Ollama chat chunk (handles both API styles)."""
    if hasattr(chunk, "message"):
        return getattr(chunk.message, "content", "") or ""
    if isinstance(chunk, dict):
        return chunk.get("message", {}).get("content", "")
    return ""


def _get_installed_models() -> list:
    """Return the list of locally installed model objects."""
    response = ollama.list()
    if hasattr(response, "models"):
        return response.models
    if isinstance(response, dict):
        return response.get("models", [])
    return []


def _model_attr(model: object, *attrs: str, default: object = None) -> object:
    """
    Safely retrieve a nested attribute chain from a model response object.

    Handles both attribute-style (Pydantic) and dict-style responses.
    """
    current: object = model
    for attr in attrs:
        if current is None:
            return default
        if hasattr(current, attr):
            current = getattr(current, attr)
        elif isinstance(current, dict):
            current = current.get(attr)
        else:
            return default
    return current if current is not None else default


# ──────────────────────────────────────────────────────────────────────────────
# CLI group
# ──────────────────────────────────────────────────────────────────────────────

@click.group()
@click.version_option("1.0.0", prog_name="omm")
def cli() -> None:
    """omm — Ollama Model Manager.

    \b
    Manage, benchmark, and compare your local Ollama models.
    Run 'omm COMMAND --help' for subcommand help.
    """


# ──────────────────────────────────────────────────────────────────────────────
# omm list
# ──────────────────────────────────────────────────────────────────────────────

@cli.command("list")
def cmd_list() -> None:
    """List all locally available Ollama models."""
    _check_ollama()
    try:
        models = _get_installed_models()
    except Exception as exc:
        console.print(f"[red]Failed to list models:[/] {exc}")
        sys.exit(1)

    if not models:
        console.print(
            "[yellow]No models installed.[/] "
            "Pull one with: [bold]omm pull llama3.2[/]"
        )
        return

    table = Table(
        title="[bold]Installed Ollama Models[/]",
        show_header=True,
        header_style="bold cyan",
        border_style="blue",
        show_lines=False,
    )
    table.add_column("Name", style="bold white", min_width=22)
    table.add_column("Size", justify="right", style="green", min_width=10)
    table.add_column("Parameters", justify="right", style="yellow", min_width=12)
    table.add_column("Family", style="magenta", min_width=12)
    table.add_column("Modified", style="dim", min_width=16)

    for m in models:
        name = str(_model_attr(m, "name", default="unknown"))
        size_bytes = int(_model_attr(m, "size", default=0))
        size_str = _fmt_bytes(size_bytes)
        param_size = str(_model_attr(m, "details", "parameter_size", default="?"))
        family = str(_model_attr(m, "details", "family", default="?"))
        modified_raw = str(_model_attr(m, "modified_at", default=""))

        modified = modified_raw
        if modified_raw:
            try:
                dt = datetime.fromisoformat(modified_raw.replace("Z", "+00:00"))
                modified = dt.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                modified = modified_raw[:16]

        table.add_row(name, size_str, param_size, family, modified)

    console.print(table)
    console.print(f"\n[dim]Total: {len(models)} model(s)[/]")


# ──────────────────────────────────────────────────────────────────────────────
# omm pull
# ──────────────────────────────────────────────────────────────────────────────

@cli.command("pull")
@click.argument("model")
def cmd_pull(model: str) -> None:
    """Pull MODEL from the Ollama registry with a live progress bar."""
    _check_ollama()
    console.print(f"Pulling [bold cyan]{model}[/]…\n")

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeElapsedColumn(),
        console=console,
    )

    task_id = None
    last_status = ""

    try:
        with progress:
            for update in ollama.pull(model, stream=True):
                status = str(_model_attr(update, "status", default=""))
                total = int(_model_attr(update, "total", default=0) or 0)
                completed = int(_model_attr(update, "completed", default=0) or 0)

                if status != last_status:
                    last_status = status
                    if task_id is not None:
                        progress.remove_task(task_id)
                    task_id = progress.add_task(
                        description=status[:55],
                        total=total if total else None,
                        completed=completed,
                    )
                elif task_id is not None and total:
                    progress.update(task_id, total=total, completed=completed)

    except Exception as exc:
        msg = str(exc).lower()
        if "not found" in msg or "manifest unknown" in msg:
            console.print(
                f"\n[red]Model '{model}' not found in registry.[/] "
                "Check the name at [link=https://ollama.com/library]ollama.com/library[/link]."
            )
        else:
            console.print(f"\n[red]Pull failed:[/] {exc}")
        sys.exit(1)

    console.print(f"\n[bold green]✓[/] Model [bold]{model}[/] pulled successfully.")


# ──────────────────────────────────────────────────────────────────────────────
# omm remove
# ──────────────────────────────────────────────────────────────────────────────

@cli.command("remove")
@click.argument("model")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
def cmd_remove(model: str, yes: bool) -> None:
    """Remove a locally installed model."""
    _check_ollama()

    if not yes:
        confirmed = click.confirm(
            f"Delete model [bold]{model}[/]? This cannot be undone."
        )
        if not confirmed:
            console.print("[yellow]Aborted.[/]")
            return

    try:
        ollama.delete(model)
        console.print(f"[bold green]✓[/] Model [bold]{model}[/] removed.")
    except Exception as exc:
        msg = str(exc).lower()
        if "not found" in msg or "no such" in msg:
            console.print(f"[red]Model '{model}' not found.[/]")
        else:
            console.print(f"[red]Failed to remove model:[/] {exc}")
        sys.exit(1)


# ──────────────────────────────────────────────────────────────────────────────
# omm benchmark
# ──────────────────────────────────────────────────────────────────────────────

def _sample_resources(
    samples: list[dict],
    stop_event: threading.Event,
    interval: float = 0.5,
) -> None:
    """
    Background thread: record CPU% and process RSS every *interval* seconds.

    Appends {"cpu": float, "mem_mb": float} dicts to *samples* until
    *stop_event* is set.
    """
    proc = psutil.Process(os.getpid())
    while not stop_event.is_set():
        try:
            cpu = psutil.cpu_percent(interval=None)
            mem_mb = proc.memory_info().rss / (1024 ** 2)
            samples.append({"cpu": cpu, "mem_mb": mem_mb})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break
        time.sleep(interval)


@cli.command("benchmark")
@click.argument("model")
@click.option(
    "--prompt", "prompt_text",
    default=_DEFAULT_PROMPT,
    show_default=True,
    help="Prompt to send for each run",
)
@click.option(
    "--runs",
    default=3,
    show_default=True,
    type=click.IntRange(1, 20),
    help="Number of inference runs",
)
def cmd_benchmark(model: str, prompt_text: str, runs: int) -> None:
    """Benchmark MODEL's inference speed and resource usage."""
    _check_ollama()
    BENCHMARKS_DIR.mkdir(exist_ok=True)

    console.print(
        Panel(
            f"[bold]Model:[/]  {model}\n"
            f"[bold]Prompt:[/] {prompt_text[:100]}\n"
            f"[bold]Runs:[/]   {runs}",
            title="[bold cyan]Benchmark Configuration[/]",
            border_style="cyan",
        )
    )

    run_results: list[dict] = []
    all_resource_samples: list[dict] = []

    for run_num in range(1, runs + 1):
        console.print(f"\n[dim]Run {run_num}/{runs}…[/]")

        stop_event = threading.Event()
        run_samples: list[dict] = []

        monitor = threading.Thread(
            target=_sample_resources,
            args=(run_samples, stop_event),
            daemon=True,
        )

        first_token_time: Optional[float] = None
        response_text = ""
        token_count = 0

        start = time.perf_counter()
        monitor.start()

        try:
            stream = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt_text}],
                stream=True,
            )
            for chunk in stream:
                if first_token_time is None:
                    first_token_time = time.perf_counter() - start
                delta = _extract_chat_content(chunk)
                response_text += delta
                token_count += _count_tokens(delta)

        except Exception as exc:
            stop_event.set()
            msg = str(exc).lower()
            if "not found" in msg or "no such" in msg:
                console.print(
                    f"[bold red]Error:[/] Model '{model}' not found. "
                    f"Pull it with: [bold]ollama pull {model}[/]"
                )
            else:
                console.print(f"[bold red]Ollama error:[/] {exc}")
            sys.exit(1)
        finally:
            stop_event.set()
            monitor.join(timeout=2)

        elapsed = time.perf_counter() - start
        tps = token_count / elapsed if elapsed > 0 else 0.0
        ftl = first_token_time or 0.0

        run_results.append(
            {
                "run": run_num,
                "tokens": token_count,
                "elapsed_s": round(elapsed, 3),
                "tokens_per_sec": round(tps, 2),
                "first_token_latency_s": round(ftl, 3),
                "response_preview": response_text[:200],
            }
        )
        all_resource_samples.extend(run_samples)

    # ── Per-run table ─────────────────────────────────────────────────────────
    run_table = Table(
        title=f"[bold]Benchmark Results — {model}[/]",
        show_header=True,
        header_style="bold magenta",
        border_style="magenta",
    )
    run_table.add_column("Run", justify="center", style="dim", width=5)
    run_table.add_column("Tokens", justify="right")
    run_table.add_column("Time (s)", justify="right")
    run_table.add_column("Tok/s", justify="right", style="green")
    run_table.add_column("1st Token (s)", justify="right", style="yellow")

    for r in run_results:
        run_table.add_row(
            str(r["run"]),
            str(r["tokens"]),
            f"{r['elapsed_s']:.3f}",
            f"{r['tokens_per_sec']:.2f}",
            f"{r['first_token_latency_s']:.3f}",
        )
    console.print(run_table)

    # ── Summary stats ─────────────────────────────────────────────────────────
    avg_tps = sum(r["tokens_per_sec"] for r in run_results) / len(run_results)
    min_tps = min(r["tokens_per_sec"] for r in run_results)
    max_tps = max(r["tokens_per_sec"] for r in run_results)
    avg_lat = sum(r["first_token_latency_s"] for r in run_results) / len(run_results)
    avg_elapsed = sum(r["elapsed_s"] for r in run_results) / len(run_results)
    min_elapsed = min(r["elapsed_s"] for r in run_results)
    max_elapsed = max(r["elapsed_s"] for r in run_results)
    min_lat = min(r["first_token_latency_s"] for r in run_results)
    max_lat = max(r["first_token_latency_s"] for r in run_results)
    peak_cpu = max((s["cpu"] for s in all_resource_samples), default=0.0)
    peak_mem = max((s["mem_mb"] for s in all_resource_samples), default=0.0)

    summary_table = Table(
        title="[bold]Summary[/]",
        show_header=True,
        header_style="bold cyan",
        border_style="cyan",
    )
    summary_table.add_column("Metric", style="bold")
    summary_table.add_column("Avg", justify="right")
    summary_table.add_column("Min", justify="right")
    summary_table.add_column("Max", justify="right")

    summary_table.add_row(
        "Tokens/sec",
        f"[green]{avg_tps:.2f}[/]",
        f"{min_tps:.2f}",
        f"{max_tps:.2f}",
    )
    summary_table.add_row(
        "Elapsed (s)",
        f"{avg_elapsed:.3f}",
        f"{min_elapsed:.3f}",
        f"{max_elapsed:.3f}",
    )
    summary_table.add_row(
        "1st Token (s)",
        f"[yellow]{avg_lat:.3f}[/]",
        f"{min_lat:.3f}",
        f"{max_lat:.3f}",
    )
    summary_table.add_row("Peak CPU %", f"[red]{peak_cpu:.1f}%[/]", "—", "—")
    summary_table.add_row("Peak RAM MB", f"[red]{peak_mem:.0f}[/]", "—", "—")

    console.print(summary_table)

    # ── Save JSON results ─────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = model.replace(":", "_").replace("/", "_")
    output_path = BENCHMARKS_DIR / f"{safe_name}_{ts}.json"
    payload = {
        "model": model,
        "prompt": prompt_text,
        "runs": runs,
        "timestamp": datetime.now().isoformat(),
        "results": run_results,
        "summary": {
            "avg_tokens_per_sec": round(avg_tps, 2),
            "min_tokens_per_sec": round(min_tps, 2),
            "max_tokens_per_sec": round(max_tps, 2),
            "avg_elapsed_s": round(avg_elapsed, 3),
            "avg_first_token_latency_s": round(avg_lat, 3),
            "peak_cpu_pct": round(peak_cpu, 1),
            "peak_ram_mb": round(peak_mem, 1),
        },
    }
    output_path.write_text(json.dumps(payload, indent=2))
    console.print(f"\n[dim]Results saved → {output_path}[/]")


# ──────────────────────────────────────────────────────────────────────────────
# omm compare
# ──────────────────────────────────────────────────────────────────────────────

def _run_model_timed(
    model_name: str,
    prompt_text: str,
) -> tuple[str, float, float, int]:
    """
    Run *model_name* with *prompt_text* and return
    (response_text, elapsed_s, first_token_latency_s, token_count).
    """
    response = ""
    first_token_time: Optional[float] = None
    token_count = 0
    start = time.perf_counter()

    try:
        stream = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt_text}],
            stream=True,
        )
        for chunk in stream:
            if first_token_time is None:
                first_token_time = time.perf_counter() - start
            delta = _extract_chat_content(chunk)
            response += delta
            token_count += _count_tokens(delta)
    except Exception as exc:
        return f"[red][ERROR] {exc}[/red]", 0.0, 0.0, 0

    elapsed = time.perf_counter() - start
    return response, elapsed, first_token_time or 0.0, token_count


@cli.command("compare")
@click.argument("model1")
@click.argument("model2")
@click.option(
    "--prompt", "prompt_text",
    default=_DEFAULT_PROMPT,
    show_default=True,
    help="Prompt sent to both models",
)
def cmd_compare(model1: str, model2: str, prompt_text: str) -> None:
    """Compare MODEL1 and MODEL2 side-by-side with the same prompt."""
    _check_ollama()

    console.print(
        Panel(
            f"[bold]Model 1:[/] [green]{model1}[/]\n"
            f"[bold]Model 2:[/] [yellow]{model2}[/]\n"
            f"[bold]Prompt:[/]  {prompt_text[:100]}",
            title="[bold cyan]Model Comparison[/]",
            border_style="cyan",
        )
    )

    results: dict[str, tuple[str, float, float, int]] = {}
    for model_name in (model1, model2):
        with console.status(
            f"[bold cyan]Running {model_name}…[/]", spinner="dots"
        ):
            results[model_name] = _run_model_timed(model_name, prompt_text)

    resp1, elapsed1, ftl1, tok1 = results[model1]
    resp2, elapsed2, ftl2, tok2 = results[model2]

    # Truncate long responses for display
    display1 = resp1[:1400] + ("\n\n[dim]…truncated[/]" if len(resp1) > 1400 else "")
    display2 = resp2[:1400] + ("\n\n[dim]…truncated[/]" if len(resp2) > 1400 else "")

    panel1 = Panel(
        Markdown(display1),
        title=f"[bold green]{model1}[/]",
        border_style="green",
        padding=(1, 2),
    )
    panel2 = Panel(
        Markdown(display2),
        title=f"[bold yellow]{model2}[/]",
        border_style="yellow",
        padding=(1, 2),
    )
    console.print(Columns([panel1, panel2], equal=True))

    # ── Speed comparison ──────────────────────────────────────────────────────
    tps1 = tok1 / elapsed1 if elapsed1 > 0 else 0.0
    tps2 = tok2 / elapsed2 if elapsed2 > 0 else 0.0

    def winner(val1: float, val2: float, higher_is_better: bool = True) -> str:
        if val1 == val2:
            return "[dim]tie[/]"
        if (val1 > val2) == higher_is_better:
            return f"[bold green]{model1}[/]"
        return f"[bold yellow]{model2}[/]"

    speed_table = Table(
        title="[bold]Speed Comparison[/]",
        show_header=True,
        header_style="bold magenta",
        border_style="magenta",
    )
    speed_table.add_column("Metric", style="bold")
    speed_table.add_column(model1, justify="right", style="green")
    speed_table.add_column(model2, justify="right", style="yellow")
    speed_table.add_column("Faster", justify="center")

    speed_table.add_row(
        "Total time (s)",
        f"{elapsed1:.3f}",
        f"{elapsed2:.3f}",
        winner(elapsed1, elapsed2, higher_is_better=False),
    )
    speed_table.add_row(
        "Tokens/sec",
        f"{tps1:.2f}",
        f"{tps2:.2f}",
        winner(tps1, tps2, higher_is_better=True),
    )
    speed_table.add_row(
        "1st token (s)",
        f"{ftl1:.3f}",
        f"{ftl2:.3f}",
        winner(ftl1, ftl2, higher_is_better=False),
    )
    speed_table.add_row("Approx. tokens", str(tok1), str(tok2), "—")

    console.print(speed_table)


# ──────────────────────────────────────────────────────────────────────────────
# omm recommend
# ──────────────────────────────────────────────────────────────────────────────

@cli.command("recommend")
@click.option(
    "--ram-gb",
    type=float,
    default=None,
    metavar="N",
    help="Available system RAM in GB (filters out models that won't fit)",
)
@click.option(
    "--use-case",
    type=click.Choice(["code", "chat", "analysis"]),
    default=None,
    help="Primary intended use case",
)
def cmd_recommend(ram_gb: Optional[float], use_case: Optional[str]) -> None:
    """Recommend models based on available RAM and use case."""
    candidates = list(_MODELS_DB)

    # Filter by RAM (leave 15% headroom)
    if ram_gb is not None:
        candidates = [m for m in candidates if m["ram_gb"] <= ram_gb * 0.85]

    # Sort: use-case match first, then by RAM ascending
    if use_case:
        candidates.sort(
            key=lambda m: (
                0 if use_case in m["use_cases"] else 1,
                m["ram_gb"],
            )
        )
    else:
        candidates.sort(key=lambda m: m["ram_gb"])

    title_parts = ["[bold]Model Recommendations[/]"]
    if ram_gb is not None:
        title_parts.append(f"RAM ≤ {ram_gb} GB")
    if use_case:
        title_parts.append(f"use case: {use_case}")
    table_title = " — ".join(title_parts)

    table = Table(
        title=table_title,
        show_header=True,
        header_style="bold cyan",
        border_style="cyan",
    )
    table.add_column("Model", style="bold white", min_width=22)
    table.add_column("Params", justify="right", style="yellow", min_width=8)
    table.add_column("RAM", justify="right", style="green", min_width=8)
    table.add_column("Best For", style="magenta", min_width=24)
    table.add_column("Notes", no_wrap=False)

    for m in candidates[:10]:
        use_label = ", ".join(m["use_cases"])
        fit_mark = " [bold green]✓[/]" if (use_case and use_case in m["use_cases"]) else ""
        table.add_row(
            m["name"] + fit_mark,
            f"{m['params_b']}B",
            f"{m['ram_gb']:.1f} GB",
            use_label,
            m["notes"],
        )

    console.print(table)

    if candidates:
        best = candidates[0]
        console.print(
            f"\n[bold green]Top pick:[/] [bold]{best['name']}[/] — {best['notes']}"
        )
        console.print(
            f"[dim]Pull it with:[/] [bold]omm pull {best['name']}[/]"
        )
    else:
        console.print(
            "\n[yellow]No models match your constraints.[/] "
            "Try increasing [bold]--ram-gb[/] or removing [bold]--use-case[/]."
        )


# ──────────────────────────────────────────────────────────────────────────────
# omm serve-check
# ──────────────────────────────────────────────────────────────────────────────

@cli.command("serve-check")
def cmd_serve_check() -> None:
    """Check Ollama server status, version, and loaded models."""
    import urllib.error
    import urllib.request

    base = "http://localhost:11434"

    # ── Connectivity & version ────────────────────────────────────────────────
    try:
        with urllib.request.urlopen(f"{base}/api/version", timeout=4) as resp:
            data = json.loads(resp.read().decode())
        version = data.get("version", "unknown")
        console.print(
            f"[bold green]✓[/] Ollama is running — version [bold]{version}[/]"
        )
    except urllib.error.URLError:
        console.print(
            "[bold red]✗[/] Ollama is NOT reachable at localhost:11434.\n"
            "Start it with: [bold]ollama serve[/]"
        )
        sys.exit(1)
    except Exception as exc:
        console.print(f"[bold red]✗[/] Unexpected error: {exc}")
        sys.exit(1)

    # ── Currently loaded models ───────────────────────────────────────────────
    running_models: list[dict] = []
    try:
        with urllib.request.urlopen(f"{base}/api/ps", timeout=4) as resp:
            ps_data = json.loads(resp.read().decode())
        running_models = ps_data.get("models", [])
    except Exception:
        pass

    if running_models:
        loaded_table = Table(
            title="[bold]Currently Loaded Models[/]",
            show_header=True,
            header_style="bold yellow",
            border_style="yellow",
        )
        loaded_table.add_column("Model", style="bold white")
        loaded_table.add_column("Size", justify="right", style="green")
        loaded_table.add_column("VRAM", justify="right", style="cyan")
        loaded_table.add_column("Expires At", style="dim")

        for m in running_models:
            name = m.get("name", "unknown")
            size = _fmt_bytes(m.get("size", 0))
            vram = _fmt_bytes(m.get("size_vram", 0))
            expires = m.get("expires_at", "")
            if expires:
                try:
                    dt = datetime.fromisoformat(expires.replace("Z", "+00:00"))
                    expires = dt.strftime("%H:%M:%S")
                except ValueError:
                    expires = expires[:19]
            loaded_table.add_row(name, size, vram, expires)

        console.print(loaded_table)
    else:
        console.print("[dim]No models currently loaded in memory.[/]")

    # ── Installed model count & total disk ────────────────────────────────────
    try:
        installed = _get_installed_models()
        total_bytes = sum(
            int(_model_attr(m, "size", default=0) or 0) for m in installed
        )
        console.print(
            f"\n[bold]Installed models:[/] {len(installed)} "
            f"([dim]total on disk: {_fmt_bytes(total_bytes)}[/])"
        )
    except Exception:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli()
