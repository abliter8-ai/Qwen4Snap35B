#!/usr/bin/env python3
"""IP-555: a 300K context on a Snap Qwen4 lane with the prompt cache and checkpoints on the NVMe (copy of the IP-546
test: memory every 2 s, and the slot switch at the middle depth too). Runs ON the Snap against a lane on a test port.

usage: context_test.py <out dir> [--base http://127.0.0.1:18091] [--depths 100000,200000,300000]

One document grows in three steps (the server keeps the common prefix), with a needle near the end of each step and
one near the start. At each depth: exact recall of every needle so far, prefill speed of the new part, decode speed,
memory. At the middle depth: the same prompt again (warm reuse). At the last depth: another conversation takes the
slot, then the deep one returns (from the disk part of the prompt cache).
Results: <out>/results.jsonl (one line per step), <out>/memory.csv (every 20 s), <out>/DONE at the end.
Stdlib only."""
import json, os, random, subprocess, sys, threading, time, urllib.request

OUT = sys.argv[1]
def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
BASE = opt("--base", "http://127.0.0.1:18091")
DEPTHS = [int(x) for x in opt("--depths", "100000,200000,300000").split(",")]
os.makedirs(OUT, exist_ok=True)
RES = open(os.path.join(OUT, "results.jsonl"), "a")

def post(path, body, timeout=14400):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.load(r)

def ntok(text):
    return len(post("/tokenize", {"content": text}, 600)["tokens"])

def memory():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree", "Cached", "SwapFree", "SwapTotal", "AnonPages"):
            m[k] = int(v.split()[0]) // 1024
    out = subprocess.run(["ps", "-eo", "rss,comm"], capture_output=True, text=True).stdout
    rss = {"server": 0, "npud": 0}
    for line in out.splitlines()[1:]:
        r, c = line.split(None, 1)
        if c.strip().startswith("llama-serv"): rss["server"] += int(r) // 1024
        if c.strip() == "npud": rss["npud"] += int(r) // 1024
    return {"avail_mib": m["MemAvailable"], "swap_used_mib": m["SwapTotal"] - m["SwapFree"], "cached_mib": m["Cached"],
            "server_rss_mib": rss["server"], "npud_rss_mib": rss["npud"]}

STOP = False
def sampler():
    with open(os.path.join(OUT, "memory.csv"), "a") as f:
        f.write("epoch,avail_mib,swap_used_mib,cached_mib,server_rss_mib,npud_rss_mib\n")
        while not STOP:
            m = memory()
            f.write(f"{int(time.time())},{m['avail_mib']},{m['swap_used_mib']},{m['cached_mib']},{m['server_rss_mib']},{m['npud_rss_mib']}\n"); f.flush()
            time.sleep(2)

def record(step, **kw):
    line = {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "step": step, **kw, "mem": memory()}
    RES.write(json.dumps(line) + "\n"); RES.flush()
    print(json.dumps(line)[:600], flush=True)

# ---- the document: field log entries that do not repeat, with five needles ----
rng = random.Random(546)  # the IP-546 document
STATIONS = ["Kestrel", "Harrow", "Lindqvist", "Marrow Point", "Tessaly", "Okapi Ridge", "Vane", "Dunmore", "Castellan", "Yarrow",
            "Pell", "Saltmarsh", "Ibex", "Corvane", "Hollin", "Quillon", "Brack", "Ostrander", "Fenwick", "Mirelle"]
ROCKS = ["basalt", "gneiss", "shale", "dolerite", "sandstone", "tuff", "granite", "chert", "limestone", "schist", "peridotite", "marl"]
WINDS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
EVENTS = ["the drill bit was replaced", "the generator ran on the reserve tank", "two crates went back to the depot",
          "the radio mast was lowered for the night", "a supply truck arrived before noon", "the core barrel jammed for an hour",
          "the survey line was moved forty metres uphill", "rain stopped work after lunch", "the camp cook reported low flour",
          "a fox was seen near the sample tent", "the theodolite was recalibrated", "the team crossed the river on foot",
          "fog held the helicopter on the ground", "the night shift found a cracked hose", "the geologist redrew the east section"]
VAULTS = ["Amber", "Cobalt", "Juniper", "Meridian", "Sorrel"]
CODES = {v: f"{rng.randrange(100000, 999999)}" for v in VAULTS}

def entry(i):
    return (f"Entry {i:05d}: the team at station {rng.choice(STATIONS)} logged {rng.randrange(3, 97)} samples of {rng.choice(ROCKS)} "
            f"on day {rng.randrange(1, 365)}, wind from the {rng.choice(WINDS)}, {rng.choice(EVENTS)}, and the depth gauge read "
            f"{rng.randrange(12, 1890)} metres.")

def needle(v):
    return f"SECURITY NOTE: the access code for vault {v} is {CODES[v]}. Keep this line with the log."

ENTRIES = [entry(i) for i in range(1, 9001)]  # about 430K tokens
BLOCK = 250
counts = [ntok("\n".join(ENTRIES[i:i + BLOCK]) + "\n") for i in range(0, len(ENTRIES), BLOCK)]
per_entry = sum(counts) / len(ENTRIES)
record("document", entries=len(ENTRIES), tokens=sum(counts), tokens_per_entry=round(per_entry, 2), props_n_ctx=get("/props").get("default_generation_settings", {}).get("n_ctx"))

def entries_for(tokens):
    total = 0
    for b, c in enumerate(counts):
        if total + c > tokens:
            return b * BLOCK + int((tokens - total) / per_entry)
        total += c
    return len(ENTRIES)

# needle positions (entry index): one near the start, then one near the end of each depth, and one in the middle of the last part
cuts = [entries_for(d - 600) for d in DEPTHS]          # 600 tokens of room for the needles, the question and the template
place = {VAULTS[0]: int(cuts[0] * 0.12), VAULTS[1]: int(cuts[0] * 0.93), VAULTS[2]: int(cuts[1] * 0.96),
         VAULTS[3]: int((cuts[1] + cuts[2]) / 2), VAULTS[4]: int(cuts[2] * 0.985)}
def document(n_entries):
    lines = []
    by_pos = {p: v for v, p in place.items()}
    for i in range(n_entries):
        lines.append(ENTRIES[i])
        if i in by_pos: lines.append(needle(by_pos[i]))
    return "This is the field log of a geological survey.\n\n" + "\n".join(lines)

def chat(content, max_tokens, step, **note):
    body = {"model": "qwen4-35b-a3b-iq3xxs", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True, "stream": False}
    t0 = time.time()
    try:
        r = post("/v1/chat/completions", body)
    except Exception as e:
        record(step, error=repr(e)[:300], wall_s=round(time.time() - t0, 1), **note); return None
    t = r.get("timings", {}); u = r.get("usage", {})
    text = (r["choices"][0]["message"].get("content") or "").strip()
    record(step, wall_s=round(time.time() - t0, 1), prompt_tokens=u.get("prompt_tokens"), prefill_tokens=t.get("prompt_n"),
           prefill_s=round((t.get("prompt_ms") or 0) / 1000, 1), prefill_tps=round(t.get("prompt_per_second") or 0, 1),
           cached_tokens=t.get("cache_n", (u.get("prompt_tokens_details") or {}).get("cached_tokens")),
           gen_tokens=t.get("predicted_n"), decode_tps=round(t.get("predicted_per_second") or 0, 2), text=text[:400], **note)
    return text

def ask_needles(doc, vaults, step):
    q = ("\n\nQuestion: what are the access codes for these vaults, in this order: " + ", ".join(vaults) +
         "? Answer with the codes only, separated by commas.")
    text = chat(doc + q, 60, step, expected=[CODES[v] for v in vaults])
    ok = text is not None and [x.strip() for x in text.replace(".", "").split(",")] == [CODES[v] for v in vaults]
    record(step + ":verdict", exact=ok)
    return ok

threading.Thread(target=sampler, daemon=True).start()
record("start", depths=DEPTHS, cuts=cuts, needles_at_entry=place)
chat("Reply with exactly OK.", 8, "smoke")
ESSAY = "\n\nTask: write about 250 words on how the work at the stations changed with the weather. Use only the log."
for n, (depth, cut) in enumerate(zip(DEPTHS, cuts)):
    doc = document(cut)
    k = f"{depth // 1000}K"
    ask_needles(doc, VAULTS[:n + 2] if n < 2 else VAULTS, f"needles@{k}")            # prefill of the new part
    chat(doc + ESSAY, 320, f"decode@{k}")                                             # tail edit, then decode at depth
    if n == 1:
        chat(doc + ESSAY, 16, f"warm-reuse@{k}")                                      # the same prompt again
        ask_needles(doc, VAULTS[:3][::-1], f"tail-edit@{k}")                           # the same document, another question
        chat("Explain in three sentences how a heat pump works.", 120, f"other-conversation@{k}")
        ask_needles(doc, VAULTS[:3], f"return@{k}")                                      # back from the disk cache
deep = document(cuts[-1])
chat("Explain in three sentences how a heat pump works.", 120, "other-conversation")   # another conversation takes the slot
ask_needles(deep, VAULTS[::-1], f"return@{DEPTHS[-1] // 1000}K")                       # the deep conversation returns
STOP = True
record("end")
open(os.path.join(OUT, "DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
