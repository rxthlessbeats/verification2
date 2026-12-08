"""Resend stored verifier requests to another model, everything else unchanged.

Takes the exact request bodies of a finished verifier run (same prompt, same
rendered trajectory, temperature 0), swaps only the model, streams the reply and
parses it with the pipeline's parse_response. Rows keep the original labels.

Usage: model_swap.py RUN_DIR BENCH CONDITION MODEL OUT_DIR [LIMIT]
  RUN_DIR  e.g. outputs/dojo-aw/train (reads every verifier*/ in it)
Env: LABEL=correct|wrong keeps one native label (FR and FA use disjoint rows);
     SAMPLE=N keeps a seeded random N of those; BUDGET=USD stops new sends once
     the total cost of every outputs/model-swap-*/**/results.jsonl reaches it.
"""
import glob
import json
import os
import random
import threading
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verification2.agents.verifier import parse_response
from verification2.core.registry import spec

run, bench, cond, model, out = sys.argv[1:6]
limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
endpoint = "https://ai-gateway.vercel.sh/v1/chat/completions"

# Latest ok result per trajectory, and the request body that produced it.
rows, bodies = {}, {}
dirs = sorted(glob.glob(f"{run}/verifier*"), key=lambda p: (p != f"{run}/verifier", p))
for d in dirs:
    for line in open(f"{d}/requests.jsonl"):
        r = json.loads(line)
        bodies[r["request_id"]] = r["request"]
    for line in open(f"{d}/results.jsonl"):
        r = json.loads(line)
        if r["status"] == "ok" and r["benchmark"] == bench and r["condition"] == cond:
            rows[r["traj_id"]] = r
base_model = next(iter(bodies.values()))["model"]
key = os.environ[spec(base_model).api_key_env]

done_path = out / "results.jsonl"
done = set()
if done_path.exists():
    done = {json.loads(l)["traj_id"] for l in done_path.open() if json.loads(l)["status"] == "ok"}
label = os.environ.get("LABEL")
pool_rows = sorted(rows.values(), key=lambda r: r["traj_id"])
if label:
    pool_rows = [r for r in pool_rows if r["label_correct"] == (label == "correct")]
if os.environ.get("SAMPLE"):
    pool_rows = random.Random(0).sample(pool_rows, min(int(os.environ["SAMPLE"]), len(pool_rows)))
todo = [r for r in pool_rows if r["traj_id"] not in done][:limit]
budget = float(os.environ.get("BUDGET", "inf"))
lock = threading.Lock()


def spent():
    total = 0.0
    for path in glob.glob("outputs/model-swap-*/**/results.jsonl", recursive=True):
        for line in open(path):
            total += ((json.loads(line).get("usage") or {}).get("cost") or 0)
    return total


spend = [spent()]


def send(row):
    with lock:
        if spend[0] >= budget:
            return dict(traj_id=row["traj_id"], task_id=row["task_id"], benchmark=bench,
                        condition=cond, label_correct=row["label_correct"], model=model,
                        status="skipped", error="budget reached", total_ms=0)
    body = dict(bodies[row["request_id"]], model=model, stream=True,
                stream_options={"include_usage": True})
    req = urllib.request.Request(
        endpoint, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    start, content, usage = time.time(), [], None
    base = dict(traj_id=row["traj_id"], task_id=row["task_id"], benchmark=bench,
                condition=cond, label_correct=row["label_correct"], model=model,
                base_verdict=row["verdict"], base_request_id=row["request_id"])
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    content.append((choice.get("delta") or {}).get("content") or "")
        with lock:
            spend[0] += (usage or {}).get("cost") or 0
        answer = parse_response("".join(content))
        return dict(base, status="ok", verdict=answer["verdict"], reason=answer["reason"],
                    usage=usage, total_ms=int((time.time() - start) * 1000))
    except Exception as exc:  # noqa: BLE001 - record and continue
        return dict(base, status="error", error=f"{type(exc).__name__}: {exc}"[:300],
                    raw_text="".join(content)[:2000], total_ms=int((time.time() - start) * 1000))


print(f"{model} | {bench} {cond} label={label or 'all'} | {len(todo)} to send "
      f"({len(done)} done, {len(rows)} total) | spent so far ${spend[0]:.2f}, budget ${budget}", flush=True)
with ThreadPoolExecutor(8) as pool, done_path.open("a") as f:
    for i, r in enumerate(pool.map(send, todo), 1):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        cost = (r.get("usage") or {}).get("cost")
        print(f"{i}/{len(todo)} {r['status']} {r['total_ms'] // 1000}s label={'C' if r['label_correct'] else 'W'} "
              f"{r.get('verdict') or r.get('error')} cost={cost} total=${spend[0]:.2f}", flush=True)
