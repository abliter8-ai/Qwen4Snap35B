#!/usr/bin/env python3
"""IP-542: decode speed of draft settings on a Snap whose lane is stopped (CPU only; decode never uses the NPU).
usage: decode_bench.py <config.json> <output dir>
Each session is one server start from the lane tree: every fixture prompt twice (128 tokens, temperature 0, thinking off).
Prints the median by domain and whether the text equals the first session's text."""
import json, os, signal, statistics, subprocess, sys, time
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
D = Path.home() / "inference/qwen4-lane"
sys.path.insert(0, str(D / "bench/tests/bench"))
from client import Endpoint  # noqa: E402

fixture = json.loads((D / "bench/scripts/ip538/snap/cpu_panel_fixture.json").read_text())
samples = []
for domain in ("code", "json", "prose"):
    samples.extend([x for x in fixture["samples"] if x["domain"] == domain][:2])
extra = {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False}
extra.update(cfg.get("request", {}))
MODEL = "qwen4-bench"
ref = None
for i, s in enumerate(cfg["sessions"]):
    port = 18900 + i
    cmd = [str(D / "bin/llama-server"), "-m", str(D / s["model"]), "--ngram-file", str(D / "model/Qwen4-35B-A3B-ngram-BF16.gguf"), "--defer-ple",
           "--alias", MODEL, "--host", "127.0.0.1", "--port", str(port), "--device", "none", "-ngl", "0", "-c", "32768", "-np", "1", "-t", "8", "-tb", "8",
           "-b", "1024", "-ub", "1024", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-rtr", "--jinja", "--reasoning-format", "deepseek",
           "--temp", "0", "--top-k", "1"] + s.get("args", [])
    log = (out / f"{s['name']}.server.log").open("w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, LD_LIBRARY_PATH=str(D / "bin"), **s.get("env", {})))
    res = {"session": s["name"], "args": s.get("args", []), "model": s["model"], "decode": []}
    try:
        end = time.monotonic() + 900
        while True:
            r = subprocess.run(["curl", "-s", "-m", "3", f"http://127.0.0.1:{port}/health"], capture_output=True, text=True)
            if '"ok"' in r.stdout:
                break
            if proc.poll() is not None or time.monotonic() > end:
                raise RuntimeError(f"server not healthy (exit {proc.poll()})")
            time.sleep(1)
        ep = Endpoint(f"http://127.0.0.1:{port}/v1", MODEL, mode="direct", label=s["name"], strict_usage=True, includes_reasoning_tokens=True)
        warm = ep.stream([{"role": "user", "content": "Warm up with one short sentence."}], 32, 0, 900, extra)
        assert not warm["error"], warm["error"]
        for x in samples * 2:
            r = ep.stream([{"role": "user", "content": x["prompt"]}], cfg.get("max_tokens", 128), cfg.get("temperature", 0), 3600, extra)
            assert not r["error"], r["error"]
            res["decode"].append({"domain": x["domain"], "repeat": x["repeat"], "decode_tps": r["decode_tps"], "completion_tokens": r["completion_tokens"], "text": r["text"]})
        res["rss_mib"] = int([l for l in Path(f"/proc/{proc.pid}/status").read_text().splitlines() if l.startswith("VmRSS")][0].split()[1]) // 1024
    except Exception as exc:  # noqa: BLE001
        res["error"] = repr(exc)[:1000]
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(180)
        except subprocess.TimeoutExpired:
            res["error"] = res.get("error", "") + " server did not stop"
        log.close()
    res["draft_log"] = [l.strip()[:200] for l in (out / f"{s['name']}.server.log").read_text(errors="replace").splitlines() if "draft" in l and "acc" in l][-3:]
    (out / f"{s['name']}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if res["decode"]:
        by = {d: round(statistics.median(v["decode_tps"] for v in res["decode"] if v["domain"] == d), 1) for d in ("code", "json", "prose")}
        texts = [v["text"] for v in res["decode"][:6]]
        if ref is None:
            ref = texts
        same = sum(a == b for a, b in zip(ref, texts))
        print(json.dumps({"session": s["name"], "median": round(statistics.median(v["decode_tps"] for v in res["decode"]), 2), **by,
                          "texts_same_as_first": f"{same}/6", "rss_mib": res.get("rss_mib"), "error": res.get("error")}), flush=True)
    else:
        print(json.dumps({"session": s["name"], "error": res.get("error")}), flush=True)
print(json.dumps({"done": True}), flush=True)
