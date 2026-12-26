"""How close a GSM8K choice was: for questions whose answers differ between two gsm8k_trace.py runs, HF eager (bf16,
CPU) is fed the 5-shot prompt and the shared start of the two answers, and reports the log-probability of each run's
next token there (the gap is how far apart the two choices were for the reference model).

  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 scripts/gsm8k_eager_gap.py --model-dir $MODEL_DIR \
      trace_p1.json trace_p8.json --out gap.json
"""
import argparse
import json

import torch

p = argparse.ArgumentParser()
p.add_argument("--model-dir", required=True)
p.add_argument("a")
p.add_argument("b")
p.add_argument("--out", required=True)
args = p.parse_args()

from transformers import AutoTokenizer  # noqa: E402
from transformers.models.muse_glimmer import modeling_muse_glimmer as mg  # noqa: E402

A, B = json.load(open(args.a)), json.load(open(args.b))
qs = [i for i in range(len(A["rows"])) if A["rows"][i]["text"] != B["rows"][i]["text"]]
tok = AutoTokenizer.from_pretrained(args.model_dir)
model = mg.MuseGlimmerForConditionalGeneration.from_pretrained(args.model_dir, dtype=torch.bfloat16).eval()
res = []
for q in qs:
    ra, rb = A["rows"][q], B["rows"][q]
    ids_a = tok.encode(ra["prompt"] + ra["text"], add_special_tokens=True)
    ids_b = tok.encode(rb["prompt"] + rb["text"], add_special_tokens=True)
    n_prompt = len(tok.encode(ra["prompt"], add_special_tokens=True))
    k = next((i for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y), None)
    if k is None or k < n_prompt:
        res.append({"q": q, "note": "no token-level divergence after the prompt"})
        continue
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids_a[:k]])).logits[0, -1].float()
    lp = torch.log_softmax(logits, -1)
    top = int(lp.argmax())
    r = {"q": q, "gold": ra["gold"], "pred_a": ra["pred"], "pred_b": rb["pred"], "answer_token": k - n_prompt,
         "context": tok.decode(ids_a[max(n_prompt, k - 15):k]), "token_a": tok.decode([ids_a[k]]),
         "token_b": tok.decode([ids_b[k]]), "logprob_a": round(float(lp[ids_a[k]]), 3),
         "logprob_b": round(float(lp[ids_b[k]]), 3), "eager_top1": tok.decode([top])}
    r["gap_a_minus_b"] = round(r["logprob_a"] - r["logprob_b"], 3)
    print(json.dumps(r), flush=True)
    res.append(r)
json.dump(res, open(args.out, "w"), indent=1)
