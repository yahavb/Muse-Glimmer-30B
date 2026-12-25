"""Eager reference for the sglang-neuron Muse-Glimmer image / video gate: HF transformers on CPU, greedy.

The prompt and pixels are built by the plugin's own tokenizer-side code (sglang_neuron.models.muse_glimmer.media: the
fixed shapes, the 8-frame pick, the transformers processor) from the chat template SGLang renders, so the reference
sees the same prompt ids and pixel values as the server (cross-checked against the server's MUSE_GLIMMER_MM_DUMP).

  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 scripts/muse_eager_ref.py --model-dir $MODEL_DIR \
      --mode image --media bench_inputs/lake_352x208.jpg --max-new-tokens 64 --out /cache/ref_image.json
"""
import argparse
import glob
import json
import time

import torch

p = argparse.ArgumentParser()
p.add_argument("--model-dir", default="")
p.add_argument("--mode", choices=("text", "image", "video"), required=True)
p.add_argument("--media", default="")
p.add_argument("--question", default="In at most 12 words, what do you see?")
p.add_argument("--system", default="Reasoning strength: low")
p.add_argument("--max-new-tokens", type=int, default=64)
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--dump", default="", help="a server MUSE_GLIMMER_MM_DUMP file: run on its ids and pixels instead")
p.add_argument("--prepend-bos", action="store_true", help="one more BOS before the prompt (SGLang's text path)")
p.add_argument("--score", default="", help="a muse_gate.py result JSON: teacher-force the server's reply of --mode "
               "and report where its tokens are the reference's top-1, and the margin where they are not")
p.add_argument("--out", required=True)
args = p.parse_args()

model_dir = args.model_dir or glob.glob("/cache/hf_cache/hub/models--meta-models--Muse-Glimmer-30B/snapshots/*")[0]
from transformers import AutoProcessor  # noqa: E402
from transformers.models.muse_glimmer import modeling_muse_glimmer as mg  # noqa: E402
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig  # noqa: E402

from sglang_neuron.models.muse_glimmer import media  # noqa: E402

proc = AutoProcessor.from_pretrained(model_dir)
tok = proc.tokenizer
kw = {}
if args.dump:
    d = torch.load(args.dump, weights_only=False)
    ids = d["input_ids"]
    if d["images"]:
        kw = dict(pixel_values=d["images"][0][0], image_grid_thw=torch.tensor([d["images"][0][1]]))
    if d["videos"]:
        kw = dict(pixel_values_videos=d["videos"][0][0], video_grid_thw=torch.tensor([d["videos"][0][1]]))
else:
    content = [{"type": "text", "text": args.question}]
    if args.mode != "text":
        content.insert(0, {"type": args.mode})
    msgs = [{"role": "system", "content": args.system}, {"role": "user", "content": content}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    prompt = tok.encode(text, add_special_tokens=False)
    blocks_i, blocks_v = [], []
    if args.mode == "image":
        b, pix, grid = media.image_block(proc, media.decode_image(args.media))
        blocks_i.append(b)
        kw = dict(pixel_values=pix, image_grid_thw=torch.tensor([grid]))
    elif args.mode == "video":
        frames, fps = media.decode_video(args.media)
        b, pix, grid = media.video_block(proc, frames, fps)
        blocks_v.append(b)
        kw = dict(pixel_values_videos=pix, video_grid_thw=torch.tensor([grid]))
    ids, _ = media.expand_prompt(prompt, proc.image_token_id, proc.video_token_id, blocks_i, blocks_v)

if args.prepend_bos:
    ids = [tok.bos_token_id] + ids
cfg = MuseGlimmerConfig.from_pretrained(model_dir)
cfg.vision_config.rope_parameters = {**dict(cfg.vision_config.rope_parameters or {}), "rope_type": "axial"}
dtype = getattr(torch, args.dtype)
t0 = time.time()
model = mg.MuseGlimmerForConditionalGeneration.from_pretrained(model_dir, config=cfg, dtype=dtype)
model.eval()
print(f"loaded in {time.time() - t0:.0f}s", flush=True)
input_ids = torch.tensor([ids])
kw = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in kw.items()}
if args.score:
    reply = json.load(open(args.score))[args.mode]["text"]
    served = tok.encode(reply, add_special_tokens=False)
    full = torch.tensor([ids + served])
    with torch.no_grad():
        logits = model(input_ids=full, attention_mask=torch.ones_like(full), **kw).logits[0, len(ids) - 1:-1].float()
    top = logits.argmax(-1).tolist()
    rows = []
    for i, (t, g) in enumerate(zip(served, top)):
        if t != g:
            lp = torch.log_softmax(logits[i], -1)
            rows.append({"pos": i, "served": tok.decode([t]), "ref_top1": tok.decode([g]),
                         "logprob_gap": round(float(lp[g] - lp[t]), 3)})
    res = {"mode": args.mode, "served_tokens": len(served), "top1_agree": len(served) - len(rows), "disagree": rows}
    print(json.dumps(res), flush=True)
    json.dump(res, open(args.out, "w"))
    raise SystemExit(0)
t0 = time.time()
with torch.no_grad():
    out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=args.max_new_tokens,
                         do_sample=False, **kw)
new = out[0, len(ids):].tolist()
res = {"mode": args.mode, "media": args.media, "dump": args.dump, "dtype": args.dtype, "prompt_ids": ids,
       "prompt_tokens": len(ids), "output_ids": new, "text": tok.decode(new, skip_special_tokens=False),
       "text_plain": tok.decode(new, skip_special_tokens=True), "seconds": round(time.time() - t0, 1)}
print(json.dumps({k: v for k, v in res.items() if k != "prompt_ids"}), flush=True)
json.dump(res, open(args.out, "w"))
