"""GSM8K as scripts/gsm8k_openai.py (same 5-shot prompts, stops, greedy, last-integer rule), with every answer text saved,
to find where two runs diverge. With --parallel above 1 it first runs the same questions one at a time on the same
server (written beside --out with p1 in place of the p<N>), so the two runs differ only in how many are in flight.
sglang-neuron refuses OpenAI logprobs (HTTP 400), so the closeness of the choice is scored with HF eager instead
(scripts/gsm8k_eager_gap.py).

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
p.add_argument("--no-serial", action="store_true", help="skip the one-at-a-time run before a parallel one")
args = p.parse_args()


def value(text):
    nums = re.findall(r"\d+", text.replace(",", ""))
    return int(nums[-1]) if nums else None


if args.compare:
    a, b = (json.load(open(x)) for x in args.compare)
    qs = [int(q) for q in args.questions.split(",") if q] or [i for i in range(len(a["rows"]))
                                                            if a["rows"][i]["text"] != b["rows"][i]["text"]]
    for q in qs:
        ra, rb = a["rows"][q], b["rows"][q]
        ta, tb = ra["text"], rb["text"]
        k = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        print(f"q{q}: gold {ra['gold']} | parallel {a['parallel']}: {ra['pred']} | parallel {b['parallel']}: {rb['pred']} | "
              f"first different character {k}: ...{ta[max(0, k - 60):k]!r} then {ta[k:k + 30]!r} vs {tb[k:k + 30]!r}")
        print(f"  tail A: {ta[-120:]!r}\n  tail B: {tb[-120:]!r}")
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
            "stop": ["Question", "Assistant:", "<|separator|>"]}
    req = urllib.request.Request(f"{args.url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())["choices"][0]
    return {"q": i, "gold": value(lines[i]["answer"].split("####")[-1]), "text": d["text"], "pred": value(d["text"]),
            "prompt": body["prompt"]}


def run(par, out):
    with cf.ThreadPoolExecutor(par) as ex:
        rows = list(ex.map(ask, range(args.num_questions)))
    acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    print(f"GSM8K trace parallel={par}: accuracy {acc:.3f}; wrong {[(r['q'], r['pred']) for r in rows if r['pred'] != r['gold']]}",
          flush=True)
    json.dump({"parallel": par, "rows": rows}, open(out, "w"))


if args.parallel > 1 and not args.no_serial:
    run(1, re.sub(r"p%d(\.json)$" % args.parallel, r"p1\1", args.out))
run(args.parallel, args.out)
