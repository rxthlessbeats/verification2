"""Resend failed verifier requests with streaming, unchanged otherwise.

The gateway closes non-streaming requests after ~60 s, so checks where the model
reasons longer never complete. This sends the exact stored request body (same
model, messages, temperature) with stream=true, rebuilds the reply and parses it
with the pipeline's own parser.

Usage: stream_retry.py ATTEMPT_DIR OUT_DIR [LIMIT]
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verification2.agents.verifier import parse_response
from verification2.core.registry import spec

attempt, out = Path(sys.argv[1]), Path(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=True)
done_path = out / "results.jsonl"
done = set()
if done_path.exists():
    for line in done_path.open():
        row = json.loads(line)
        if row["status"] == "ok":
            done.add(row["request_id"])

requests = {}
for line in (attempt / "requests.jsonl").open():
    row = json.loads(line)
    requests[row["request_id"]] = row["request"]
failed = [
    json.loads(line)
    for line in (attempt / "results.jsonl").open()
    if json.loads(line)["status"] != "ok"
]
failed = [r for r in failed if r["request_id"] not in done][:limit]
endpoint = "https://ai-gateway.vercel.sh/v1/chat/completions"
key = os.environ[spec(requests[failed[0]["request_id"]]["model"]).api_key_env] if failed else None


def send(row):
    body = dict(requests[row["request_id"]], stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        method="POST",
    )
    start = time.time()
    content, usage = [], None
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
        answer = parse_response("".join(content))
        return dict(row, status="ok", error=None, verdict=answer["verdict"],
                    reason=answer["reason"], usage=usage, transport="stream",
                    total_ms=int((time.time() - start) * 1000))
    except Exception as exc:  # noqa: BLE001 - record and continue
        return dict(row, status="error", error=f"{type(exc).__name__}: {exc}"[:300],
                    transport="stream", total_ms=int((time.time() - start) * 1000))


print(f"{len(failed)} to send ({len(done)} already ok)", flush=True)
with ThreadPoolExecutor(8) as pool, done_path.open("a") as f:
    for i, result in enumerate(pool.map(send, failed), 1):
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{i}/{len(failed)} {result['condition']} {result['status']} "
              f"{result['total_ms'] // 1000}s {result.get('verdict') or result.get('error')}", flush=True)
