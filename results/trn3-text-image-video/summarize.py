"""Tables from the trn3 sweep's raw results (raw/sglang, raw/vllm), as printed in README.md and docs/BLOG.md.

  python3 results/trn3-text-image-video/summarize.py [--json out.json]

GSM8K from saved answer texts (gsm8k_c<C>.json) is scored twice: the blog's last-integer rule, and a decimal-aware
rule that reads "6.00" as 6.
"""
import argparse
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=os.path.join(HERE, "raw"))
ap.add_argument("--json", default="")
args = ap.parse_args()
CS = [1, 2, 4, 8, 16, 32]


def text_load(d, c):
    out = {}
    jl = os.path.join(d, f"text_load_c{c}.jsonl")
    js = os.path.join(d, f"text_load_c{c}.json")
    if os.path.exists(jl):
        rows = [json.loads(x) for x in open(jl) if x.strip()]
        if rows:
            r = rows[-1]
            out = {"total": r.get("output_throughput"), "tpot_med": r.get("median_tpot_ms"),
                   "ttft_med": r.get("median_ttft_ms"), "completed": r.get("completed")}
    elif os.path.exists(js):
        r = json.load(open(js))
        out = {"total": r.get("output_throughput"), "tpot_med": r.get("median_tpot_ms"),
               "ttft_med": r.get("median_ttft_ms"), "completed": r.get("completed")}
    if out.get("tpot_med"):
        out["per_user"] = 1000.0 / out["tpot_med"]
    return out


def media(d, c):
    p = os.path.join(d, f"media_c{c}.json")
    if not os.path.exists(p):
        return {}
    res = {}
    for r in json.load(open(p))["bench"]:
        if r["kind"] == "cold":
            res[r["mode"]] = {"total": r["total_tps"], "per_user": r["decode_tps_med"], "ttft_med": r["ttft_med"],
                              "ttft_p90": r["ttft_p90"], "ok": r["ok"], "n": r["n"], "wall": r["wall_s"],
                              "e2e_c1": (r["wall_s"] / r["n"]) if c == 1 else None,
                              "prompt_tokens": r["prompt_tokens"]}
    return res


def last_number(text, decimals):
    nums = re.findall(r"\d+(?:\.\d+)?" if decimals else r"\d+", text.replace(",", ""))
    return float(nums[-1]) if nums else None


def gsm(d, c):
    js = os.path.join(d, f"gsm8k_c{c}.json")
    if os.path.exists(js):  # answer texts kept (gsm8k_trace.py)
        rows = json.load(open(js))["rows"]
        n = len(rows)
        out = {}
        for rule, dec in (("last_integer", False), ("decimal", True)):
            wrong = [r["q"] for r in rows if last_number(r["text"], dec) != float(r["gold"])]
            out[rule] = {"acc": (n - len(wrong)) / n, "wrong": wrong}
        return {"acc": out["last_integer"]["acc"], **out}
    p = os.path.join(d, f"gsm8k_c{c}.txt")
    if not os.path.exists(p):
        return None
    m = re.search(r"Accuracy: ([\d.]+)", open(p).read())
    return {"acc": float(m.group(1))} if m else None


def client(d):
    p = os.path.join(d, "text_client.txt")
    if not os.path.exists(p):
        return {}
    m = re.search(r"SUMMARY \S+: warm runs=\d+ completion_tokens=(\d+) ttft_s=([\d.]+) decode_tok_s=([\d.]+) "
                  r"e2e_s=([\d.]+)", open(p).read())
    return {"tokens": int(m.group(1)), "ttft": float(m.group(2)), "decode": float(m.group(3)),
            "e2e": float(m.group(4))} if m else {}


def pope(d):
    p = os.path.join(d, "pope.txt")
    if not os.path.exists(p):
        return None
    m = re.search(r"POPE-SUBSET RESULT: F1=([\d.]+) precision=([\d.]+) recall=([\d.]+)", open(p).read())
    return {"f1": float(m.group(1)), "precision": float(m.group(2)), "recall": float(m.group(3))} if m else None


def load(d):
    p = os.path.join(d, "events.log")
    return [ln.strip() for ln in open(p)] if os.path.exists(p) else []


def cell(fn, d, *a):
    v = fn(d, *a)
    return dict(v, src=os.path.relpath(d, HERE)) if v else v


R = {}
for s in ("sglang", "vllm"):
    d = os.path.join(args.raw, s)
    if not os.path.isdir(d):
        continue
    cv = json.load(open(os.path.join(d, "check_vcost.json"))) if os.path.exists(os.path.join(d, "check_vcost.json")) else {}
    R[s] = {"client": cell(client, d), "vcost": cv.get("vcost", {}),
            "check": {k: v.get("answer") for k, v in cv.get("check", {}).items()},
            "levels": {c: {"text": cell(text_load, d, c),
                           "media": media(d, c), "gsm8k": cell(gsm, d, c),
                           "error": os.path.exists(os.path.join(d, f"error_c{c}.txt"))} for c in CS},
            "pope": pope(d),
            "score": {m: json.load(open(f)) for m in ("image", "video")
                      for f in [os.path.join(d, f"score_{m}.json")] if os.path.exists(f)}}


def f(x, nd=0):
    return "-" if x is None else f"{x:.{nd}f}"


for s, r in R.items():
    print(f"== {s}")
    print(" text client:", r["client"])
    print(" vision cost:", {m: round(v["vision_cost"], 3) for m, v in r["vcost"].items() if v.get("vision_cost")})
    print(" check:", r["check"])
    print(" pope:", r["pope"])
    for m, sc in r["score"].items():
        print(f" eager score {m}: {sc['top1_agree']}/{sc['served_tokens']} disagree {sc['disagree']}")
    for c in CS:
        L = r["levels"][c]
        t, md = L["text"], L["media"]
        print(f" C={c:<2d} [{t.get('src', '-')}] text total {f(t.get('total'))} per user {f(t.get('per_user'), 1)} ttft {f(t.get('ttft_med'))} ms"
              + "".join(f" | {m} total {f(md[m]['total'])} per user {f(md[m]['per_user'], 1)} ttft {f(md[m]['ttft_med'], 3)}"
                        f" ok {md[m]['ok']}/{md[m]['n']}" for m in ("image", "video") if m in md)
              + (f" | GSM8K {L['gsm8k']['acc']}" + (f" (decimal rule {L['gsm8k']['decimal']['acc']})" if "decimal" in L["gsm8k"] else "")
                 + f" [{L['gsm8k']['src']}]" if L["gsm8k"] else "") + (" | ERROR" if L["error"] else ""))
if args.json:
    json.dump(R, open(args.json, "w"), indent=1)
