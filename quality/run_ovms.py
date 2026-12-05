#!/usr/bin/env python3
"""Run the synthetic eval set against an OpenAI-compatible OVMS endpoint (/v3/chat/completions).

Example (server defaults for sampling, i.e. omit temperature/top_p from the request):
    python run_ovms.py --port 8000 --model my-model --tag phi4_default --max-tokens 4096 --vision no --system phi --server-defaults
Example (explicit sampling):
    python run_ovms.py ... --temperature 0.8 --top-p 0.95

Writes res_<tag>.json (one record per item: score, finish reason, tokens, latency, full text).
"""
import argparse
import base64
import json
import time
import urllib.request

from items import ITEMS, final_text

PHI_SYS = ("Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. "
           "Please structure your response into two main sections: Thought and Solution using the specified format: <think> {Thought section} </think> {Solution section}. "
           "In the Thought section, detail your reasoning process in steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. Now, try to solve the following question through the above guidelines:")

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", required=True, help="model name as served")
ap.add_argument("--tag", required=True)
ap.add_argument("--max-tokens", type=int, default=2048)
ap.add_argument("--vision", choices=["yes", "no"], default="no", help="include the image items")
ap.add_argument("--system", choices=["none", "phi"], default="none", help="'phi' = the Phi-4-reasoning recommended system prompt")
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--top-p", type=float, default=1.0)
ap.add_argument("--server-defaults", action="store_true", help="omit temperature/top_p so the server's generation_config.json applies")
ap.add_argument("--ids", default="", help="comma list of item ids to run (default: all eligible)")
a = ap.parse_args()
IDS = set(a.ids.split(",")) if a.ids else None

out = []
for it in ITEMS:
    if it["image"] and a.vision != "yes":
        continue
    if IDS and it["id"] not in IDS:
        continue
    content = it["prompt"]
    if it["image"]:
        b = base64.b64encode(open(it["image"], "rb").read()).decode()
        content = [{"type": "text", "text": it["prompt"]}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}]
    msgs = ([{"role": "system", "content": PHI_SYS}] if a.system == "phi" else []) + [{"role": "user", "content": content}]
    payload = {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens}
    if not a.server_defaults:
        payload.update(temperature=a.temperature, top_p=a.top_p)
    req = urllib.request.Request(f"http://{a.host}:{a.port}/v3/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=1500)); err = None
    except Exception as e:
        r = None; err = str(e)[:200]
    lat = time.time() - t
    if r:
        m = r["choices"][0]["message"]
        txt = m.get("content") or ""
        rc = len(m.get("reasoning_content") or "")
        fr = r["choices"][0].get("finish_reason")
        ct, pt = r["usage"]["completion_tokens"], r["usage"]["prompt_tokens"]
    else:
        txt, fr, ct, pt, rc = "", "error", 0, 0, 0
    ft, closed = final_text(txt)
    score = it["check"](ft) if r else 0.0
    rec = dict(id=it["id"], cat=it["cat"], score=score, finish=fr, ctoks=ct, ptoks=pt, lat=round(lat, 2),
               tps=round(ct / lat, 1) if lat else 0, truncated=(fr == "length"), err=err, reason_chars=rc, text=txt)
    out.append(rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "text"}), flush=True)
    json.dump(out, open(f"res_{a.tag}.json", "w"))
print("DONE")
