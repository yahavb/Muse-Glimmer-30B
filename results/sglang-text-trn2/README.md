# Muse-Glimmer-30B text serving on trn2: SGLang (sglang-neuron) vs vLLM Neuron

## Toward the decode ceiling (2026-12-16, trn2, TP=8, LNC2, same client and settings)

Ceiling (estimate): a decode step reads 6.76 GB per rank (the weights; KV is small at this context). At trn2's
2.9 TB/s per chip, 725 GB/s per logical core, that is 9.3 ms, about 107 tok/s. Measured: 14.6 ms per step,
467 GB/s (64%). Device profile of one decode step (rank 0, 4 steps, sglang-neuron 45ea3f1), engine-busy span per
operation against its weight-byte floor: attention kernel 3.27 ms (floor 0.73), MLP gate_up 4.10 + down 2.09 ms
(floor 7.15, its loads overlap other work), attention output gate + o_proj 1.71 ms (floor 0.98), all-reduces 1.39 ms,
waits with no source line 3.83 ms, norms 0.59 ms, lm_head 0.35 ms.

| Change | Decode | 256-token answer | Known answers / repeats | GSM8K (100) | Kept |
| --- | --- | --- | --- | --- | --- |
| baseline (sglang-neuron 45ea3f1, the job's defaults) | 70.05 tok/s | 3.85 s | pass / identical | 0.99 | - |
| control on mg-opt2 (decode-opt + the flags below, all off) | 69.92 tok/s | 3.86 s | pass / identical | 0.99 | - |
| `SGLANG_NEURON_DECODE_CONTEXTS=512` (a 512-token decode graph beside the 2048 one) | 70.63 tok/s | 3.82 s | pass / identical | 0.99 | yes (+1.0%) |
| `MUSE_GLIMMER_TKG_MLP=1` (decode MLP through nkilib `mlp`) | 65.59 tok/s | 4.10 s | pass / identical | not run | no (-6%) |
| TP=16 at LNC1 (`m-lnc1`, `MUSE_GLIMMER_LOGICAL_NC=1`) | 67.08 tok/s | 4.03 s | pass / identical | not run | no (-4%) |
| static DMA for the decode weights (`MUSE_GLIMMER_EXTRA_CC_ARGS=--internal-disable-dge-levels=io`) | 64.30 tok/s (spread 3.2) | 4.20 s | pass / identical | 0.99 | no (-8%) |

Microbench (one logical core, T=1, H=6656, I=2496, bf16, 20 chained layers): torch MLP 0.155 ms a layer (642 GB/s,
89% of 725), nkilib `mlp` 0.152 ms: the MLP alone is near its floor. With `DECODE_CONTEXTS` the free-text answer
differs from the control's (the kernel sums a shorter masked row); known answers and GSM8K hold.

Also tried on trn2 with `DECODE_CONTEXTS=512` (control 70.75 tok/s, GSM8K 0.99), none kept: compute/collective
overlap (`--tensorizer-options=--enable-ccop-compute-overlap`) 70.75; `--enable-annotate-fsdp-cc=false` 70.75;
K loaded without the DMA transpose 70.75; the kernel's no-QK-swap layout 70.74; QKV weights on hardware DGE 67.95;
QKV weights on static descriptors 68.48; QKV projection in torch before the kernel 68.84.

## Toward the decode ceiling on trn3 (2026-12-16, trn3, LNC2, same client and settings)

Measured stream on one trn3 logical core: torch 912 GB/s, nkilib `mlp` 951 GB/s. Ceiling (estimate) at TP=8:
6.76 GB / 951 GB/s = 7.1 ms, about 141 tok/s; at TP=16 the bytes per rank halve, so about 3.6 ms plus collectives.

| Change | Decode | 256-token answer | Known answers / repeats | GSM8K (100) | Kept |
| --- | --- | --- | --- | --- | --- |
| TP=8 on 2 devices (`m-lnc2`), `DECODE_CONTEXTS=512` | 87.63 tok/s | 3.08 s | pass / identical | 0.98 | - |
| `MUSE_GLIMMER_TKG_MLP=1` | 84.36 tok/s | - | pass / identical | 0.97 | no (-3.7%) |
| `MUSE_GLIMMER_EXP_ACT=1` (gate sigmoid and MLP silu as exp + reciprocal) | 87.56 tok/s | 3.08 s | pass / identical | 0.98 | no (no change) |
| TP=16 on 4 devices (`l-lnc2`), `DECODE_CONTEXTS=512` | 118.44 tok/s | 2.29 s | pass / identical | 0.98 | yes (+35%, twice the devices) |
| TP=16, `DECODE_CONTEXTS=256,512` (same node as above; second node 119.00 vs 118.60) | 118.83 tok/s | 2.28 s | pass / identical | 0.98 | yes (+0.3%) |
| TP=32 on 8 devices (`xl-lnc2`) | 116.35 tok/s | 2.31 s | pass / identical | 0.98 | no (slower than TP=16) |
| vLLM at TP=16 (attention kernel + in-kernel KV write) | 112.27 tok/s | 2.38 s | pass / identical | 0.97 | held (GSM8K) |
| TP=32 on 4 devices at LNC1 (`l-lnc1`), `DECODE_CONTEXTS=256,512` | 108.75 tok/s | - | pass / identical | 0.98 | no (slower than TP=16) |
| TP=16, QKV projection in torch before the kernel (`MUSE_GLIMMER_TKG_QKV_OUTSIDE=1`) | 118.21 tok/s | 2.29 s | pass / identical | - | no |
| TP=16, decode MLP as one LNC2 NKI kernel (`MUSE_GLIMMER_MY_MLP=1`, per-core padded weights) | 117.04 tok/s | - | pass / identical | 0.99 | no (-1.5%) |
| TP=16, `--chunked-prefill-size 512` (time to first token 0.132 s vs 0.138) | 118.85 tok/s | 2.28 s | pass / identical | 0.96 | no (GSM8K) |
| vLLM at TP=16 on the SDK 2.33 image (same as SGLang) | 110.14 tok/s | 2.43 s | pass / identical | 0.98 | reference |

More measured at TP=16 shapes (LNC2, 26 layers a graph, one rank; each bench time includes about 12 us a layer of
graph launch and copy, estimate):

- The MLP is limited by its weight stream, not by compute: an NKI MLP that only loads the weights takes 59.4 us a
  layer, the full one 62.9 (torch 69.3). Loads alternating between the Sync and GpSimd DMA queues reach 59.4 with
  full compute, but only with weights pre-tiled per partition (77.9 in the model's layout). In the model, the
  separate MLP kernel saves about 6 us a layer but the phase before it grows about 9 us (its weight stream cannot
  start before its input), hence the 117.04 above.
- An NKI MLP issued inside the same kernel before nkilib's attention overlaps it by about 12 us a layer only when its
  weights use a different DMA queue than the attention's (96.3 against 64.4 + 44.0). Using that needs the
  all-reduces in the kernel, and an in-kernel all-reduce at LNC2 returns zeros (HBM buffers) or fails to schedule
  (SBUF or shared HBM buffers). Not pursued at TP=16.
- All-reduce at TP=16 (104 chained, with a scale op): 14.7 us at 128 values, 16.7 at 6656, 22.2 at 26624, so about
  14 us is fixed. The runtime's algorithm switches (mesh, recursive doubling, kangaring, hierarchical, hybrid ring)
  all give 16.8-17.4 us.
- The attention kernel takes about 32 us a layer on the device; its QKV matmul is the largest line (about 16 us).
- Four tokens a step cost the MLP the same as one (73.0 against 73.9 us a layer). Prompt-lookup speculation on the
  saved answers would accept about 1.1 tokens a step; the checkpoint has no draft heads.
- Time to first token: a one-token request spends about 100 ms in the prefill forward. Halving the context (1024)
  saves 5.6 ms, a 512-token chunk 6 ms: the prefill cost is mostly fixed, not yet explained.

All-reduces at TP=32 (LNC1 profile): 105 a step, median 20.5 us each, about 2.15 ms a step (TP=16: 10.1 us, about
1.06 ms). Overlapping them with the next weight loads, tested as microbenchmarks on 32 ranks at TP=32 shapes
(52 layers, one NKI kernel per layer): in torch, all-reduces alone 2.22 ms, MLP matmuls alone 3.01 ms, both 5.14 ms
(no overlap). A fused NKI kernel for the block after attention (both all-reduces in the kernel, three norms, two
residual adds, the MLP; output within 0.02 of torch after 52 layers): 116.7 us a layer against torch's 114.5; with
the all-reduces replaced by plain copies, 72.7 us. The all-reduces stay exposed (about 44 us a layer) inside one
kernel too, so this idea is refuted. Issuing the all-reduce first or on a single row changed nothing (116.9-118.9).
Weight copies issued from the Scalar engine cost that engine 1.38 ms over 52 layers (136.2 us a layer); issued from
GpSimd only, as torch does, 116.7.

At TP=16 these changed nothing (control 118.44-118.60, same-node repeat 0.01 tok/s): backend
`--enable-dma-desc-reuse`, `--enable-dma-prefetch`, `--enable-dma-bw-sharing`, the hardware-DGE trigger-engine
options, `-O3`, gate and up as two matmuls (`MUSE_GLIMMER_SPLIT_MLP`); the nkilib `mlp` was slower (114.23).
Also at TP=16 with `DECODE_CONTEXTS=256,512` (control 118.83 / 119.00 on two nodes), none kept: static DMA for the
decode weights 81.06; attention in torch instead of the kernel (`MUSE_GLIMMER_TKG_ATTN=0`) 73.10; the decode mask
built once a step and shared by every layer (`MUSE_GLIMMER_TKG_FULL_MASK`) 118.83 and the repeats differ; a
128-token decode graph as well 118.82; the kernel without QK-swap 119.00.
Per layer (profile of the kept config, tensor-engine markers): the attention part takes 67 us against about 14 us of
weight reads (estimate), the MLP part 84 us against about 52 us. DMA runs at 93 GB/s per physical core in the
attention part and 309 GB/s in the MLP part: the MLP's weight loads do not start under the attention kernel.
TP=16 profile (one decode step): 8.54 ms; MLP 3.66 ms (floor about 2.73, estimate), waits 2.59 ms (GpSimd 1.67 of
it, issuing and waiting on the MLP's weight copies), attention output gate + o_proj 0.83 ms, norms 0.61 ms.

TP=8 profile (one decode step): 11.54 ms, 588 GB/s per rank (62% of the stream ceiling); MLP 6.19 ms (floor 5.45),
attention kernel about 4.0 ms, attention output gate + o_proj 1.51 ms, norms 0.66 ms, lm_head 0.28 ms.

## Under load: SGLang vs vLLM on trn3 (2026-12-17, TP=16, LNC2, SDK 2.33)

One server per concurrency C, built for C sequences (SGLang `--max-running-requests C`, sglang-neuron 9c69b63;
vLLM `--max-num-seqs C`, `num_seqs_buckets [C]`, KV blocks 256·C+256 so all C fit, vllm-neuron muse-tkg-attn).
Client: random tokens, 512 in / 256 out, 4·C prompts, at most C in flight (`sglang.bench_serving`,
`vllm bench serve --ignore-eos`). Per-user speed is 1000 / median TPOT. vLLM's server log shows all C running at once.

| C | SGLang total tok/s | SGLang median TPOT ms | vLLM total tok/s | vLLM median TPOT ms | GSM8K-100 SGLang / vLLM |
| --- | --- | --- | --- | --- | --- |
| 1 | 107.39 | 8.88 | 105.54 | 9.18 | |
| 2 | 174.13 | 10.87 | 170.60 | 11.22 | |
| 4 | 323.54 | 11.37 | 302.91 | 12.40 | |
| 8 | 527.27 | 13.23 | 483.65 | 15.08 | 0.98 / 0.98 |
| 16 | 778.75 | 16.85 | 699.11 | 20.00 | 0.98 / 0.98 |
| 32 | 1041.99 | 23.01 | 903.43 | 29.27 | 0.97 / 0.97 |

- A vLLM server built for 1-32 sequences in one (buckets [1,2,4,8,16,32], 4096 KV blocks) is slower at low load:
  81.42 tok/s total at C=1 (TPOT 11.96 ms) and 84.55 tok/s single-request decode, against 105.54 / 110.14 when built
  for one sequence. With 4096 blocks it also ran at most 15 requests (vLLM reserves the full 2048-token context per
  sequence), so its C=32 point was 650.70. Not used in the chart.
- A vLLM C=2 server with 512 KV blocks ran one request at a time (89.87 tok/s); rerun with 768 blocks above.

## Current (2026-11-18, sglang-neuron 266a248, Muse job defaults, same node and settings as below)

| Server | Time to first token | Decode | 256-token answer | GSM8K (100 questions) |
| --- | --- | --- | --- | --- |
| SGLang + `MUSE_GLIMMER_TKG_ATTN=1` + `MUSE_GLIMMER_NEURON_MODEL_TYPE=transformer` (`muse-glimmer-30b-sglang-job.yaml`) | 0.209 s | 69.61 tok/s | 3.87 s | 0.99 |
| SGLang + `MUSE_GLIMMER_TKG_ATTN=1` | 0.217 s | 66.40 tok/s | 4.06 s | 0.98 |
| SGLang, one-hot KV gather only (2026-11-17 default) | 0.241 s | 44.64 tok/s | 5.95 s | 0.98 |
| vLLM Neuron (`muse-glimmer-30b-vllm-text-job.yaml`, one-hot KV gather) | 0.193 s | 59.81 tok/s | 4.46 s | 0.95 |

SGLang decodes 16% faster than vLLM (69.61 vs 59.81 tok/s) and answers 13% sooner (3.87 vs 4.46 s). Spread over the 3
warm runs 0.01 tok/s; the free-text answer is identical over 4 runs and coherent (it differs from the one-hot-only
build's: the kernel computes attention in its own precision). The two known-answer prompts are unchanged.

What changed (device profile, rank 0, one decode step, sglang-neuron's serve-window profile):
- Before: 22.9 ms per step. The K/V index write (`k_cache[slots // bs, :, slots % bs] = k`) copied each 2 MB cache
  slice out and back per layer (2.4 ms per step), the one-hot gather and its transposes took 2.8 ms, and each physical
  core moved 4.6 GB per step.
- `MUSE_GLIMMER_TKG_ATTN=1` runs the decode's attention through nkilib's `attention_block_tkg` (the platform's dense
  decode kernel): QKV projection, the weight-less Q/K RMSNorm, RoPE, attention over the row's pages (a sliding layer's
  window by `swa_start_pos_ids`) and a one-slot K/V write in place. The output gate and o_proj stay in torch.
- After: 14.6 ms per step, 3.4 GB per physical core (about the weights alone). The next cost is the MLP's weight stream
  (gate_up 2.6 ms, down 1.7 ms per step), loaded by software DGE on GpSimd (GpSimd busy 6.5 ms).
- `--model-type=transformer` (vLLM Neuron's): 44.64 -> 45.68 tok/s on the one-hot build, byte-identical answers;
  66.40 -> 69.58 tok/s with the kernel.

Refuted on 2026-11-18: `--internal-disable-dge-levels=io` (static DMA for the weights) 37.62 tok/s against 45.68;
`hwdge` is not a DGE level of neuronx-cc 2.28.

## History

Same node (trn2.48xlarge), same claim (`m-lnc2`, 2 devices, LNC2), TP=8, context 2048, one request at a time,
greedy, the same client (`scripts/sglang_text_client.py`): 63-token prompt "Explain quantum computing in simple terms.",
256 tokens out, median of 3 warm runs (spread 0.00 s on every row).

| Server | Build | KV pool | TTFT | Decode | 256-token answer |
| --- | --- | --- | --- | --- | --- |
| vLLM Neuron (`muse-glimmer-30b-vllm-text-job.yaml`) | vllm-neuron `muse-glimmer-30b` fb32962b, DLC 0.29.0.1.2.0 | 512 x 32 = 16,384 tokens | 0.390 s | 12.39 tok/s | **20.98 s** |
| SGLang (`muse-glimmer-30b-sglang-job.yaml`) | sglang-neuron fork `muse-glimmer-text` 8515b53, image v0.1.0 | default, 305K tokens (7.56 GB/rank) | 0.642 s | 6.27 tok/s | 41.29 s |
| SGLang, `--max-total-tokens 16384` | sglang-neuron dafe0e1 | 16,384 tokens (0.41 GB/rank) | 0.428 s | 11.18 tok/s | 23.24 s |
| SGLang, 16K pool + `MUSE_GLIMMER_KV_ONEHOT_GATHER=1` (the job's default) | sglang-neuron f607a28 | 16,384 tokens | 0.239 s | 44.64 tok/s | **5.95 s** |

Answers: the two known-answer prompts (391, Paris) are identical across all three. The free-text answer is identical
between the two SGLang rows (byte for byte) and differs from vLLM from character 317 (bf16 numerics of two compiled
stacks; both answers coherent).

GSM8K (first 100 questions, SGLang's `python3 -m sglang.test.few_shot_gsm8k`, 5-shot, greedy, the plugin's own
accuracy check): SGLang 16K pool **0.97**, with the one-hot gather **0.98**; 0 invalid answers on both.

The one-hot build's free-text answer is deterministic (identical over 4 runs) and differs from the gather build from
character 144 (both coherent; the gather build and vLLM also differ from each other, from character 317).

## Findings

- SGLang's decode is device-bound: one decode program per token, back to back (system trace, rank 0: 161.3 ms per
  execution, 161.3 ms start to start); its 106 collectives take 1.5 ms of it.
- The decode's cost grows with the KV pool: 305K tokens 6.27 tok/s, 16K tokens 11.18 tok/s, same output. The cost is
  the KV page gather, which grows with the pool it reads from (below); the K/V write is not it.
- The decode device profile (16K pool, sglang-neuron dafe0e1, rank 0, 2 steps of 91 ms) put the KV page gather
  (`self.k_cache[table]`, graph.py) at about 45 ms of GpSimd per step, plus its copies and transposes on the other
  engines: a dynamic DMA of small descriptors. The one-hot matmul over the pool (static reads, one 1 x term per
  output element) replaces it: 89.4 -> 22.4 ms per token.
- Refuted (dense decode, `MUSE_GLIMMER_DENSE_DECODE`): attending over the whole pool, the row's slots from the block
  table's inverse: 50.25 tok/s, but the answer depends on where the request's pages sit in the pool (the first run and
  the prefix-cache runs differ), so not kept.
- Refuted: the K/V write as rows of a `[slots, d]` view (`MUSE_GLIMMER_KV_ROW_WRITE`): 6.25 tok/s at the big pool, 11.11
  at 16K (no change); the warm-up's in-place check passed, so the write was not the pool-size cost.
- Refuted: the gather as an `index_select` of whole pages (`MUSE_GLIMMER_KV_ROW_GATHER`): 10.92 tok/s against 11.18.
- Refuted: compiling with `--model-type=transformer` (vLLM's) instead of the platform's generic type: 6.16 tok/s
  against 6.27, and the greedy repeat stopped being identical (`MUSE_GLIMMER_NEURON_MODEL_TYPE`, off by default).
