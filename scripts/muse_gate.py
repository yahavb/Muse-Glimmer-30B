"""Greedy gate for the sglang-neuron Muse-Glimmer image / video path: one chat request per mode (the request lbw-web's
/api/describe sends: system "Reasoning strength: low", user [media, question], temperature 0), the raw reply with
special tokens kept, compared with the eager reference (scripts/muse_eager_ref.py) token text for token text.

  python3 scripts/muse_gate.py --url http://127.0.0.1:30000 --ref-dir /cache/mg-muse/ref --modes image,video,text
"""
import argparse
import base64
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:30000")
p.add_argument("--model", default="Muse-Glimmer-30B")
p.add_argument("--inputs", default=os.path.join(os.path.dirname(HERE), "bench_inputs"))
p.add_argument("--image", default="lake_352x208.jpg")
p.add_argument("--video", default="cat_12f_16fps_352x208.mp4")
p.add_argument("--modes", default="image,video,text")
p.add_argument("--max-tokens", type=int, default=128)
p.add_argument("--runs", type=int, default=2)
p.add_argument("--ref-dir", default="")
p.add_argument("--ref-suffix", default="_bf16_128")
p.add_argument("--out", default="")
args = p.parse_args()

QUESTION = "In at most 12 words, what do you see?"
TEXT_QUESTION = "In at most 12 words, describe a calm mountain lake."


def data_url(path, mime):
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def request(mode):
    if mode == "text":
        content = [{"type": "text", "text": TEXT_QUESTION}]
    elif mode == "image":
        content = [{"type": "image_url", "image_url": {"url": data_url(os.path.join(args.inputs, args.image),
                                                                         "image/jpeg")}},
                   {"type": "text", "text": QUESTION}]
    else:
        content = [{"type": "video_url", "video_url": {"url": data_url(os.path.join(args.inputs, args.video),
                                                                         "video/mp4")}},
                   {"type": "text", "text": QUESTION}]
    body = {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens, "skip_special_tokens": False,
            "messages": [{"role": "system", "content": "Reasoning strength: low"},
                         {"role": "user", "content": content}]}
    req = urllib.request.Request(args.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    msg = out["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    return text, out.get("usage", {}), time.time() - t0


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


results, ok = {}, True
for mode in args.modes.split(","):
    runs = [request(mode) for _ in range(args.runs)]
    text, usage, dt = runs[0]
    r = {"text": text, "usage": usage, "seconds": round(dt, 2), "repeat_identical": all(t == text for t, _, _ in runs)}
    ref_path = os.path.join(args.ref_dir, f"{mode}{args.ref_suffix}.json") if args.ref_dir else ""
    if ref_path and os.path.exists(ref_path):
        ref = json.load(open(ref_path))
        r["ref_text"] = ref["text"]
        r["ref_prompt_tokens"] = ref["prompt_tokens"]
        r["match"] = text == ref["text"]
        r["common_prefix_chars"] = common_prefix(text, ref["text"])
        r["prompt_tokens_match"] = usage.get("prompt_tokens") == ref["prompt_tokens"]
        ok &= r["match"]
    results[mode] = r
    print(f"GATE {mode}: prompt_tokens={usage.get('prompt_tokens')} completion={usage.get('completion_tokens')} "
          f"{dt:.2f}s repeat_identical={r['repeat_identical']} match={r.get('match')} "
          f"prefix={r.get('common_prefix_chars')}/{len(r.get('ref_text', ''))} "
          f"ref_prompt_tokens={r.get('ref_prompt_tokens')}\n  server: {text!r}\n  ref:    {r.get('ref_text')!r}",
          flush=True)
if args.out:
    json.dump(results, open(args.out, "w"), indent=1)
print("GATE", "PASS" if ok else "DIFF")
