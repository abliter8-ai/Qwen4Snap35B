#!/usr/bin/env python3
"""IP-543: decode speed of draft settings on a Snap whose lane is stopped (CPU only; decode never uses the NPU).
usage: draft_bench.py <config.json> <output dir>
Each session is one server start from ~/inference/ip543/bin. Panels (server timings, non-streamed):
  greedy   the six fixture prompts twice, 128 tokens, temperature 0, thinking off (comparable to IP-542)
  think    six task prompts with two seeds, 320 tokens, thinking on, the lane's sampling (1.0 / 0.95 / 20)
  gthink   the six task prompts, 320 tokens, thinking on, temperature 0 (greedy thinking text)
  nothink  the six task prompts, 320 tokens, thinking off, the NoThink route's sampling (0.7 / 0.8 / 20 / presence 1.5)
  exact    400 short samples of one prompt with a spread answer (three random digits), for exact_check.py
Each session writes the engine's per-step trace (IP543_TRACE) and, per request, the trace line count after it.
A session with "endpoint_port" measures a server that already runs (the lane's unit): no start, no stop, no trace."""
import json, os, signal, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
L = Path.home() / "inference/qwen4-lane"
B = Path.home() / "inference/ip543/bin"
MODEL = "qwen4-bench"
fixture = json.loads(next(f for f in (L / "bench/scripts/ip538/snap/cpu_panel_fixture.json", L / "qual/cpu_panel_fixture.json") if f.exists()).read_text())
greedy = [x for d in ("code", "json", "prose") for x in [y for y in fixture["samples"] if y["domain"] == d][:2]] * 2
TASKS = [
    ("debug", "This Python function should return the k most frequent words of a text, most frequent first, ties in alphabetical order. "
              "It gives wrong results for ties. Find the fault and give the corrected function.\n\n"
              "def top_k(text, k):\n    counts = {}\n    for w in text.lower().split():\n        counts[w] = counts.get(w, 0) + 1\n"
              "    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)\n    return [w for w, _ in items[:k]]\n"),
    ("extract", "Extract the order below into JSON with the keys customer, email, items (list of objects with sku, name, quantity, unit_price), "
                "shipping_address (object with street, city, postcode, country), and total. Output only the JSON.\n\n"
                "Order from Maria Keane (maria.keane@example.org): 3 x oak shelf brackets (SKU OB-221) at 7.50 each, 1 x wall anchor kit "
                "(SKU WA-10) at 4.20, 2 x pine shelf 80 cm (SKU PS-080) at 18.00 each. Ship to 14 Harbour Row, Galway, H91 X2P4, Ireland. Total 62.70."),
    ("explain", "Explain to a new engineer how TCP congestion control works, from slow start to fast recovery, and why it matters for a service "
                "that sends many small responses."),
    ("refactor", "Refactor this class so that the retry policy can be tested without network access. Give the new code.\n\n"
                 "import time, requests\n\nclass Fetcher:\n    def get(self, url):\n        for attempt in range(5):\n            try:\n"
                 "                r = requests.get(url, timeout=3)\n                if r.status_code == 200:\n                    return r.json()\n"
                 "            except requests.RequestException:\n                pass\n            time.sleep(2 ** attempt)\n        raise RuntimeError('failed')\n"),
    ("plan", "You are a coding agent. Plan the steps to add per-client rate limiting to an Express API that runs on three instances behind a load "
             "balancer, then write the middleware."),
    ("compare", "Compare B-trees and LSM trees for a write-heavy time-series workload with range reads. Give a recommendation and the main risk."),
]
PANELS = {
    "greedy": [({"domain": x["domain"], "prompt": x["prompt"]}, {"max_tokens": 128, "temperature": 0, "reasoning_effort": "off",
                                                               "chat_template_kwargs": {"enable_thinking": False}}) for x in greedy],
    "think": [({"domain": n, "prompt": p}, {"max_tokens": 320, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": seed})
              for seed in (1234, 99) for n, p in TASKS],
    "gthink": [({"domain": n, "prompt": p}, {"max_tokens": 320, "temperature": 0}) for n, p in TASKS],
    "nothink": [({"domain": n, "prompt": p}, {"max_tokens": 320, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "seed": 1234,
                                             "reasoning_effort": "off"}) for n, p in TASKS],
    # distribution check (exact_check.py): many short samples of a prompt with a spread answer, one seed each
    "exact": [({"domain": "digits", "prompt": "Reply with exactly three digits chosen at random, separated by single spaces, and nothing else."},
               {"max_tokens": 8, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1000 + i, "reasoning_effort": "off"}) for i in range(400)],
    # the stricter check: adjacent random tokens (each digit is a drafted position) and no top_p cut (a token at the
    # edge of the nucleus moves in or out with the last bits of the logits, which differ between batch sizes)
    "exact2": [({"domain": "digits8", "prompt": "Reply with exactly eight digits chosen at random, with no spaces and nothing else."},
                {"max_tokens": 12, "temperature": 1.0, "top_p": 1.0, "top_k": 40, "seed": 1000 + i, "reasoning_effort": "off"}) for i in range(500)],
}


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def lines(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 0


for i, s in enumerate(cfg["sessions"]):
    ext = s.get("endpoint_port")
    port = ext or 18950 + i
    trace = out / f"{s['name']}.trace"
    if trace.exists():
        trace.unlink()
    if ext:
        MODEL = s.get("alias", "qwen4-35b-a3b-iq3xxs")
    s.setdefault("model", "")
    cmd = [str(B / "llama-server"), "-m", str(L / s["model"]), "--ngram-file", str(L / "model/Qwen4-35B-A3B-ngram-BF16.gguf"), "--defer-ple",
           "--alias", MODEL, "--host", "127.0.0.1", "--port", str(port), "--device", "none", "-ngl", "0", "-c", "32768", "-np", "1", "-t", "8", "-tb", "8",
           "-b", "1024", "-ub", "1024", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-rtr", "--jinja", "--chat-template-file", str(L / "chat_template.jinja"),
           "--reasoning-format", "deepseek", "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"] + s.get("args", [])
    env = dict(os.environ, LD_LIBRARY_PATH=str(B), IP543_TRACE=str(trace), **s.get("env", {}))
    log = (out / f"{s['name']}.server.log").open("w")
    proc = None if ext else subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    res = {"session": s["name"], "args": s.get("args", []), "env": s.get("env", {}), "model": s["model"], "requests": []}
    try:
        end = time.monotonic() + 900
        while True:
            r = subprocess.run(["curl", "-s", "-m", "3", f"http://127.0.0.1:{port}/health"], capture_output=True, text=True)
            if '"ok"' in r.stdout:
                break
            if (proc is not None and proc.poll() is not None) or time.monotonic() > end:
                raise RuntimeError("server not healthy")
            time.sleep(1)
        post(port, {"model": MODEL, "messages": [{"role": "user", "content": "Warm up with one short sentence."}], "max_tokens": 32, "temperature": 0,
                    "reasoning_effort": "off", "cache_prompt": False})
        for panel in s.get("panels", cfg.get("panels", ["greedy", "think", "nothink"])):
            for meta, kw in PANELS[panel]:
                if panel in ("exact", "exact2") and "exact_seed_base" in s:
                    kw = dict(kw, seed=s["exact_seed_base"] + kw["seed"] - 1000)
                r = post(port, {"model": MODEL, "messages": [{"role": "user", "content": meta["prompt"]}], "cache_prompt": False, **kw})
                t, m = r["timings"], r["choices"][0]["message"]
                res["requests"].append({"panel": panel, "domain": meta["domain"], "seed": kw.get("seed"), "n": t["predicted_n"], "ms": round(t["predicted_ms"], 1),
                                        "tps": round(t["predicted_per_second"], 2), "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                                        "reasoning_chars": len(m.get("reasoning_content") or ""), "content": (m.get("content") or ""),
                                        "finish": r["choices"][0].get("finish_reason"), "trace_end": lines(trace)})
        if proc is not None:
            res["rss_mib"] = int([l for l in Path(f"/proc/{proc.pid}/status").read_text().splitlines() if l.startswith("VmRSS")][0].split()[1]) // 1024
    except Exception as exc:  # noqa: BLE001
        res["error"] = repr(exc)[:1000]
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(180)
            except subprocess.TimeoutExpired:
                res["error"] = res.get("error", "") + " server did not stop"
        log.close()
    (out / f"{s['name']}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    line = {"session": s["name"]}
    for panel in ("greedy", "gthink", "think", "nothink", "exact", "exact2"):
        rs = [x for x in res["requests"] if x["panel"] == panel]
        if not rs:
            continue
        line[panel] = round(sum(x["n"] for x in rs) / (sum(x["ms"] for x in rs) / 1000), 2)
        if panel == "greedy":
            for d in ("code", "json", "prose"):
                line[d] = round(statistics.median(x["tps"] for x in rs if x["domain"] == d), 1)
        dn, da = sum(x["draft_n"] or 0 for x in rs), sum(x["draft_n_accepted"] or 0 for x in rs)
        line[panel + "_acc"] = f"{da}/{dn}"
    line.update(rss_mib=res.get("rss_mib"), error=res.get("error"))
    print(json.dumps(line), flush=True)
print(json.dumps({"done": True}), flush=True)
