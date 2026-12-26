"""GSM8K as scripts/gsm8k_openai.py (same 5-shot prompts, stops, greedy, last-integer rule), with every answer text and
the top-5 log-probabilities of each generated token saved, to find where two runs (e.g. 1 and 8 requests in flight)
diverge and how close the choice was.

  python3 scripts/gsm8k_trace.py --url http://127.0.0.1:30000 --parallel 8 --out /tmp/trace_p8.json
  python3 scripts/gsm8k_trace.py --compare a.json b.json --questions 78
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:30000")
p.add_argument("--model", default="Muse-Glimmer-30B")
p.add_argument("--num-questions", type=int, default=100)
p.add_argument("--parallel", type=int, default=8)
p.add_argument("--data", default="/tmp/gsm8k_test.jsonl")
p.add_argument("--out", default="")
p.add_argument("--compare", nargs=2, default=None)
p.add_argument("--questions", default="")
args = p.parse_args()


def value(text):
    nums = re.findall(r"\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


if args.compare:
    a, b = (json.load(open(x)) for x in args.compare)
    qs = [int(q) for q in args.questions.split(",") if q] or [i for i in range(len(a["rows"]))
                                                            if a["rows"][i]["pred"] != b["rows"][i]["pred"]]
    for q in qs:
        ra, rb = a["rows"][q], b["rows"][q]
        print(f"q{q}: gold {ra['gold']} | {args.compare[0]}: {ra['pred']} | {args.compare[1]}: {rb['pred']}")
        ta, tb = ra["tokens"], rb["tokens"]
        k = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), None)
        if k is None:
            print("  same tokens over the shorter answer")
            continue
        print(f"  first different token at {k}: {ta[k]!r} vs {tb[k]!r}; text before: {''.join(ta[max(0, k - 12):k])!r}")
        for name, r in ((args.compare[0], ra), (args.compare[1], rb)):
            top = r["top"][k]
            mine = top.get(r["tokens"][k])
            other = top.get((tb if r is ra else ta)[k])
            gap = None if mine is None or other is None else mine - other
            print(f"  {name} top-5 at {k}: " + ", ".join(f"{t!r} {lp:.3f}" for t, lp in sorted(top.items(), key=lambda x: -x[1]))
                  + (f" | gap to the other run's token {gap:.3f}" if gap is not None else " | other token not in top 5"))
        print(f"  answer A tail: {ra['text'][-160:]!r}\n  answer B tail: {rb['text'][-160:]!r}")
    raise SystemExit(0)

if not os.path.exists(args.data):
    urllib.request.urlretrieve("https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl", args.data)
lines = [json.loads(x) for x in open(args.data)]


def example(i, answer):
    s = "Question: " + lines[i]["question"] + "\nAnswer:"
    return s + " " + lines[i]["answer"] if answer else s


shots = "".join(example(i, True) + "\n\n" for i in range(5))


def ask(i):
    body = {"model": args.model, "prompt": shots + example(i, False), "max_tokens": 512, "temperature": 0.0,
            "stop": ["Question", "Assistant:", "<|separator|>"], "logprobs": 5}
    req = urllib.request.Request(f"{args.url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())["choices"][0]
    lp = d.get("logprobs") or {}
    return {"q": i, "gold": value(lines[i]["answer"].split("####")[-1]), "text": d["text"], "pred": value(d["text"]),
            "tokens": lp.get("tokens") or [], "top": lp.get("top_logprobs") or []}


with cf.ThreadPoolExecutor(args.parallel) as ex:
    rows = list(ex.map(ask, range(args.num_questions)))
acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
print(f"GSM8K trace parallel={args.parallel}: accuracy {acc:.3f}; wrong {[(r['q'], r['pred']) for r in rows if r['pred'] != r['gold']]}")
json.dump({"parallel": args.parallel, "rows": rows}, open(args.out, "w"))
