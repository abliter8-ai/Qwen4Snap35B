#!/usr/bin/env python3
"""IP-542: qualification of the running Qwen4 lane on a Snap (unit snap-qwen4, port 8091). Run on the Snap.
usage: qualify_lane.py <output.json>      Needs expected-prompts.json, real-b.txt and the bench fixture beside it."""
import json, statistics, sys, time, urllib.error, urllib.request
from pathlib import Path

here = Path(__file__).parent
BASE = "http://127.0.0.1:8091"
MODEL = "qwen4-35b-a3b-iq3xxs"
res = {"host": __import__("socket").gethostname(), "started": time.strftime("%FT%TZ", time.gmtime()), "checks": {}}
C = res["checks"]


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:300]


def chat(messages, max_tokens, **kw):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "off", "cache_prompt": False, **kw}
    t0 = time.monotonic()
    code, r = post("/v1/chat/completions", body)
    return code, r, round(time.monotonic() - t0, 2)


def msg(r):
    return r["choices"][0]["message"]


# 1. template: the server's render against the pre-flight reference
exp = json.loads((here / "expected-prompts.json").read_text())
tp = {}
for name, e in exp.items():
    code, r = post("/apply-template", {"messages": e["messages"], **e["kwargs"]})
    got = r.get("prompt") if code == 200 else None
    tp[name] = {"equal": got == e["prompt"], "code": code}
    if got is not None and got != e["prompt"]:
        n = next((i for i, (a, b) in enumerate(zip(got, e["prompt"])) if a != b), min(len(got), len(e["prompt"])))
        tp[name]["first_difference"] = [got[max(0, n - 40):n + 60], e["prompt"][max(0, n - 40):n + 60]]
C["template"] = {"pass": all(v["equal"] for v in tp.values()), "cases": tp}
print(json.dumps({"template": C["template"]["pass"], "cases": {k: v["equal"] for k, v in tp.items()}}), flush=True)

# 2. thinking controls: which effort values the lane accepts
eff = {}
for e in ("off", "low", "high", "xhigh", "none", "minimal", "medium", "max"):
    code, r, wall = chat([{"role": "user", "content": "Reply with exactly OK."}], 48, reasoning_effort=e)
    eff[e] = {"code": code, "content": (msg(r).get("content") or "")[:30] if code == 200 else str(r)[:160],
              "reasoning_chars": len(msg(r).get("reasoning_content") or "") if code == 200 else None}
code, r, wall = chat([{"role": "user", "content": "Reply with exactly OK."}], 48, chat_template_kwargs={"enable_thinking": False})
eff["enable_thinking=false with effort off"] = {"code": code}
body = {"model": MODEL, "messages": [{"role": "user", "content": "What is 17 times 23? Answer with the number."}], "max_tokens": 600}
code, r = post("/v1/chat/completions", body)
eff["no controls (default)"] = {"code": code, "content": (msg(r).get("content") or "")[:60] if code == 200 else str(r)[:160],
                                "reasoning_chars": len(msg(r).get("reasoning_content") or "") if code == 200 else None}
C["effort"] = eff
print(json.dumps({"effort": {k: (v["code"], v.get("reasoning_chars")) for k, v in eff.items()}}), flush=True)

# 3. tools round trip
tools = [{"type": "function", "function": {"name": "lookup_weather", "description": "Look up fixture weather.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
q = {"role": "user", "content": "Use lookup_weather for Dublin, then answer with the fixture result."}
code, first, _ = chat([q], 128, tools=tools, tool_choice="required")
calls = (msg(first).get("tool_calls") or []) if code == 200 else []
C["tools"] = {"pass": False, "call": calls[:1]}
if calls:
    args = json.loads(calls[0]["function"]["arguments"])
    code, final, _ = chat([q, msg(first), {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"city": args.get("city"), "temperature_c": 12, "condition": "light rain"})}], 128)
    text = (msg(final).get("content") or "") if code == 200 else ""
    C["tools"].update(final=text[:200], **{"pass": args.get("city", "").lower() == "dublin" and "12" in text and "rain" in text.lower()})
print(json.dumps({"tools": C["tools"]["pass"]}), flush=True)

# 4. needle in the middle of real text, reuse, decode at depth
text = (here / "real-b.txt").read_text()
cut = text.rfind("\n", 0, len(text) // 2) + 1
doc = "Read the following material.\n\n" + text[:cut] + "The audit code for this material is ORCHID-7731.\n" + text[cut:] + "\n\n"
code, r, wall = chat([{"role": "user", "content": doc + "What is the audit code for this material? Reply with the code only."}], 24)
t = r.get("timings", {}) if code == 200 else {}
C["needle_real"] = {"pass": code == 200 and "ORCHID-7731" in (msg(r).get("content") or ""), "prompt_tokens": r.get("usage", {}).get("prompt_tokens") if code == 200 else None,
                    "prefill_tps": round(t.get("prompt_per_second", 0), 1), "wall_s": wall}
code, r, wall = chat([{"role": "user", "content": doc + "Summarise this material in about 100 words."}], 160, cache_prompt=True)
t = r.get("timings", {}) if code == 200 else {}
C["reuse_and_depth"] = {"pass": code == 200 and (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) > 10000,
                        "cached_tokens": (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens") if code == 200 else None,
                        "decode_tps": round(t.get("predicted_per_second", 0), 1), "wall_s": wall}
print(json.dumps({"needle_real": C["needle_real"], "reuse_and_depth": C["reuse_and_depth"]}), flush=True)

# 5. marker at 31K
marker = "SNAP-IP542-QUAL"
body31 = f"Context marker {marker} is exact. " + "The filler sentence preserves the marker. " * 4450 + " Return only the exact marker."
code, r, wall = chat([{"role": "user", "content": body31}], 32)
t = r.get("timings", {}) if code == 200 else {}
C["marker_31k"] = {"pass": code == 200 and marker in (msg(r).get("content") or ""), "prompt_tokens": r.get("usage", {}).get("prompt_tokens") if code == 200 else None,
                   "prefill_tps": round(t.get("prompt_per_second", 0), 1), "wall_s": wall}
print(json.dumps({"marker_31k": C["marker_31k"]}), flush=True)

# 6. decode speed, short prompts (server timings)
fixture = json.loads((here / "cpu_panel_fixture.json").read_text())
dec = []
for x in [s for d in ("code", "json", "prose") for s in [y for y in fixture["samples"] if y["domain"] == d][:2]]:
    code, r, wall = chat([{"role": "user", "content": x["prompt"]}], 128)
    if code == 200:
        dec.append({"domain": x["domain"], "tps": round(r["timings"]["predicted_per_second"], 1), "tokens": r["usage"]["completion_tokens"]})
C["decode"] = {"median_tps": statistics.median(d["tps"] for d in dec) if dec else None, "samples": dec, "pass": len(dec) == 6}
print(json.dumps({"decode_median": C["decode"]["median_tps"], "samples": [d["tps"] for d in dec]}), flush=True)

res["pass"] = all(v.get("pass", True) for k, v in C.items() if k != "effort")
res["finished"] = time.strftime("%FT%TZ", time.gmtime())
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
print(json.dumps({"pass": res["pass"]}), flush=True)
