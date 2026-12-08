"""Verifier-only rerun on stored Jev trajectories with a new prompt file.

Usage: run_v2.py JEV_TRAJECTORIES BENCH OUT PROMPTS ATTEMPT_NAME
Each attempt writes OUT/ATTEMPT_NAME; the shared OUT/api_cache makes completed
calls free on retry.
"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
from verification2.agents import verifier as pipeline
from verification2.experiments.report import main as report

src, bench, out, prompts, name = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
out.mkdir(parents=True, exist_ok=True)
inp = out / "input.jsonl"
if not inp.exists():
    with open(src) as f, open(inp, "w") as g:
        for line in f:
            if json.loads(line).get("benchmark") == bench:
                g.write(line)
pipeline.run(SimpleNamespace(
    input=[inp], output=out / name, backend="http",
    model="alibaba/qwen3.8-flash", endpoint="https://ai-gateway.vercel.sh/v1/chat/completions",
    reasoning_effort=None, timeout=300, max_tokens=None, cache_dir=out / "api_cache",
    prompt_file=prompts, conditions=["QA", "QEA", "QRA", "QERA"], protocol=None, jobs=4))
# The stored split id covers both benchmarks of the dojo-aw experiment.
report(["--input", str(out / name), "--output", str(out / f"analysis-{name}"),
        "--benchmarks", "agentdojo", "appworld", "--partition", "train"])
