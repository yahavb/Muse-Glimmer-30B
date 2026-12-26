# Muse-Glimmer-30B on trn3: SGLang (one plugin build) vs vLLM, text, image and video

Measured 2026-12-25 and 26 on one trn3 node, `ip-192-168-192-6` (trn3-dev1), TP=16 on 4 devices (claim `l-lnc2`,
LNC2), both stacks on the same node, one after the other, with the same clients and inputs. `raw/sglang` is the
SGLang sweep at sglang-neuron fb5c50b (2026-12-25). `raw/vllm` is the vLLM sweep of 2026-12-26 (node load 10-30).
The SGLang text first token under load is from 6bbd0ef, which adds the prefill fix, measured by the prefill work on the
same node ([ledger](sglang-neuron-ledger.md), "Same config without packing"). Every point waited for the node's
1-minute load to fall below 80 (another user's generator pods shared the node's CPUs for part of the runs); each
reading is in `raw/<stack>/events.log`.

| | SGLang + sglang-neuron | vLLM + vllm-neuron |
| --- | --- | --- |
| Job | [`muse-glimmer-30b-sglang-trn3-bench-job.yaml`](../../muse-glimmer-30b-sglang-trn3-bench-job.yaml) | [`muse-glimmer-30b-vllm-trn3-bench-job.yaml`](../../muse-glimmer-30b-vllm-trn3-bench-job.yaml) |
| Image | `pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04` (SDK 2.33, SGLang 43881a7) | `pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` (SDK 2.34, vLLM 0.32) |
| Model code | yahavb/sglang-neuron `muse-glimmer-vision` at fb5c50b, and 6bbd0ef for the text first token (PR sgl-project/sglang-neuron#46) | yahavb/vllm-neuron `muse-tkg-attn` at fa94e71 |
| Flags | `MUSE_GLIMMER_` TKG_ATTN, NEURON_MODEL_TYPE=transformer, IMAGE_SHAPES=644x476, VISION_TP, PREFILL_BUCKETS=128,512 (6bbd0ef: 128,256,...,896 and PREFILL_FRESH=2), LM_HEAD_IN_OUT, TKG_FUSED_NORM, TKG_SB_OUT, MLP_SPLIT, NORM_ADD, NORM_ATTN, TKG_HEADSPLIT, HS_OPROJ, MLP_KERN; `SGLANG_NEURON_DECODE_CONTEXTS=256,512` | `MUSE_GLIMMER_` TKG_ATTN, TKG_KV_WRITE, KV_ONEHOT_GATHER; `--model-type=transformer` |
| Server per C | `--max-running-requests C`, decode graphs 1 / C/2 / C, KV pool 16384 tokens (32768 at C=32), radix cache off | `--max-num-seqs C`, sequence bucket [C], 256C+256 KV blocks, encoder cache 16 or 4C blocks, prefix caching off |
| Driver and log | [`scripts/trn3_sweep.sh`](../../scripts/trn3_sweep.sh), [job log](raw/mg-blog-sglang.log), [raw/sglang](raw/sglang) | same, [job log](raw/mg-blog-vllm.log), [raw/vllm](raw/vllm) |

Context 2048, prefill chunk 1024, reasoning parser on (`muse` / `muse_glimmer`), reasoning strength low. Tables:
`python3 summarize.py`; figures: `python3 figures.py`.

## One request

| | SGLang | vLLM | Source |
| --- | --- | --- | --- |
| Text: first token | 0.058 s | 0.102 s | `text_client.txt` (blog prompt, 256 tokens, median of 3 warm runs) |
| Text: decode | 161.69 tok/s | 112.85 tok/s | same |
| Text: 256-token answer | 1.63 s | 2.36 s | same |
| Text: first token, random 512 tokens | 64.0 ms (6bbd0ef, ledger) | 79.5 ms | `text_load_c1.txt`; fb5c50b 106 ms |
| GSM8K (100, 5-shot) | 0.98 | 0.97 | `gsm8k_c1.txt` / `gsm8k_c1.json` |
| Image: vision time | 0.058 s | 0.311 s | `check_vcost.txt` (first token with the image minus a text prompt of the same length) |
| Image: first token / decode / 256-token answer | 0.144 s / 154.37 tok/s / 1.80 s | 0.384 s / 111.77 tok/s / 2.67 s | `media_c1.txt` (4 unique requests) |
| Clip: vision time | 0.113 s | 0.479 s | `check_vcost.txt` |
| Clip: first token / decode / 256-token answer | 0.262 s / 153.65 tok/s / 1.92 s | 0.552 s / 111.73 tok/s / 2.84 s | `media_c1.txt` |
| Answer check (text, image, clip) | pass | pass | `check_vcost.txt` |
| POPE subset (100 yes + 100 adversarial no) | F1 86.49, accuracy 87.5 | F1 85.87, accuracy 87.0 | `pope.txt` |

Answers (greedy): image "A solitary tree stands in a lake before mountains under blue sky." on both; clip "White cat
wearing tortoise sunglasses by the ocean." on both.

## Under load (one server per C)

Text: `sglang.bench_serving` / `vllm bench serve`, random token ids, 512 in, 256 out, 4C prompts, at most C in flight;
per user = 1000 / median TPOT. Image and clip: `scripts/muse_bench.py`, 4C unique requests (a nonce and a 2x2 marker
pixel block, so no cache hits), at most C in flight, 256 tokens with ignore_eos; per user = median decode speed.
First token: median, client side (includes queueing).

| C | Text total (SGLang / vLLM) | Text per user | Text first token, ms (SGLang 6bbd0ef; fb5c50b) | Image total | Image per user | Image first token, s | Clip total | Clip per user | Clip first token, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 145 / 108 | 153.7 / 111.9 | 64.0 / 79.5 (106) | 142 / 96 | 154.4 / 111.8 | 0.144 / 0.384 | 133 / 90 | 153.6 / 111.7 | 0.262 / 0.552 |
| 2 | 200 / 179 | 105.9 / 93.7 | 86.7 / 130.9 (142) | 202 / 148 | 107.0 / 89.0 | 0.152 / 0.573 | 190 / 136 | 105.1 / 87.3 | 0.269 / 0.809 |
| 4 | 364 / 313 | 99.9 / 83.1 | 158.4 / 206.5 (258) | 369 / 230 | 100.3 / 72.8 | 0.232 / 0.947 | 335 / 204 | 96.1 / 69.1 | 0.403 / 1.322 |
| 8 | 629 / 498 | 90.2 / 68.2 | 252.9 / 371.8 (428) | 640 / 317 | 91.0 / 53.5 | 0.396 / 1.687 | 555 / 271 | 84.6 / 48.9 | 0.678 / 2.343 |
| 16 | 921 / 716 | 69.5 / 50.9 | 453.3 / 714.9 (770) | 942 / 393 | 71.3 / 35.3 | 0.768 / 3.217 | 773 / 325 | 63.0 / 31.2 | 1.248 / 4.400 |
| 32 | 1311 / 917 | 54.0 / 34.5 | 905.9 / 1546.2 (1509) | 1320 / 448 | 54.2 / 21.4 | 1.499 / 6.370 | 1011 / 364 | 45.4 / 18.3 | 2.510 / 8.595 |

The 6bbd0ef first token is one server for 1 to 32 users (decode graphs 1 2 4 8 16 32, pool 32768); the rest is one
server per C.

GSM8K (100, 5-shot), last-integer rule, SGLang fb5c50b / vLLM: C=1 0.98 / 0.97, C=8 0.97 / 0.98, C=16 0.97 / 0.98,
C=32 0.97 / 0.99; every cell within 2 questions, a tie within noise. vLLM's answer texts are kept
(`raw/vllm/gsm8k_c<C>.json`); SGLang's at 1 and 8 in flight (`raw/sglang/gsm8k_trace_p1.json`, `gsm8k_trace_p8.json`).
A decimal-aware rule on those texts: SGLang 0.98 and 0.98 (question 78 ends "#### 6.00"), vLLM unchanged
(0.97, 0.98, 0.98, 0.99). vLLM misses question 12 at every count (and 15, 37, 87 at some); SGLang 12 and 45.

## Accuracy against HF eager

`scripts/muse_gate.py` on a one-row server without the reasoning parser (raw reply with special tokens, 128 tokens,
two repeats), then `scripts/muse_eager_ref.py --score`: the HF bf16 eager model (CPU) is fed each server's reply and
reports where the reply's token is its own top-1, and the log-probability gap where it is not. Both servers' repeats
are identical; vLLM's 2026-12-26 gate replies equal the scored 2026-12-25 ones. Image: the same reply on both, eager top-1 on 108 of 109 tokens (one near tie, gap 0.25). Clip: SGLang 72 of 72,
vLLM 72 of 73 (one near tie, gap 0.06). Files: `raw/<stack>/score_<mode>.json`.

SGLang's GSM8K answers at 1 and 8 in flight differ on 7 of 100 questions (`raw/sglang/gsm8k_trace_p1.json`,
`gsm8k_trace_p8.json`). At the first differing token of each, HF bf16 eager gives both choices the same
log-probability (gap 0.0; `raw/sglang/gsm8k_eager_gap.json`): exact ties that batching breaks either way. Six end on
the same answer; question 78 ends "#### 6.00", right, but the last-integer rule reads 0.

## Notes

- The SGLang sweep ran while another user's generator pods shared the node for its first part (1-minute load up to
  280); each point waited for a load below 80. The vLLM sweep of 2026-12-26 ran on a quiet node (load 10-30).
- A full SGLang sweep at 6bbd0ef was started and stopped before its first server was up; its numbers are not used.
