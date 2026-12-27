# Serving Muse-Glimmer-30B on AWS Trainium with Native PyTorch and SGLang


## TL;DR

Muse-Glimmer-30B serves text, image and video on Trainium through both major open serving stacks, each with its
native Neuron plugin. On trn3 (TP=16 on 4 devices), with one sglang-neuron build for all three inputs, SGLang decodes
38-43% faster than vLLM for one request:

![SGLang decodes 38-43% faster than vLLM on trn3, for text, an image and a 12-frame clip](figures/sglang-vs-vllm-decode.svg)

SGLang reaches the first token sooner at every load, 1 to 32 users (64 against 80 ms for one user, 906 against
1,546 ms for 32), and it runs the vision tower 4-5 times faster (an image in 0.058 s against 0.311 s, the clip in
0.113 s against 0.479 s). It is ahead on POPE (F1 86.49 against 85.87), and GSM8K is a tie within noise (0.97-0.98
against 0.97-0.99, at most 2 of 100 questions apart).

<details><summary>All numbers</summary>

trn3 rows: one node (192-6), both stacks, the same clients and inputs ([results](../results/trn3-text-image-video/README.md)). vLLM is
vllm-neuron `muse-tkg-attn` fa94e71 on the vLLM 0.32 image (SDK 2.34), one run of the sweep
([log](../results/trn3-text-image-video/raw/mg-blog-vllm.log)). SGLang is sglang-neuron on the `muse-glimmer-vision` branch (PR
sgl-project/sglang-neuron#46; SDK 2.33 image) at two commits. The full sweep ran at fb5c50b
([log](../results/trn3-text-image-video/raw/mg-blog-sglang.log)). The rows marked 6bbd0ef come from that commit, which adds the prefill fix
(section 5), and from its [ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md). 6bbd0ef did not change decode (160.2 / 154.6 / 153.8 tok/s for text / image / clip at
one user).

| Stack | Hardware | Input | Vision time | Time to first token | Decode | 256-token answer | Accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vLLM + vllm-neuron | trn3, TP=16 on 4 devices | text | - | 0.102 s | 112.85 tok/s | 2.36 s | GSM8K 0.97 |
| **SGLang** fb5c50b | trn3, TP=16 on 4 devices | text | - | **0.058 s** | **161.69 tok/s** | **1.63 s** | GSM8K 0.98 |
| vLLM + vllm-neuron | trn3, TP=16 on 4 devices | text, random 512 tokens | - | 80 ms | | | |
| **SGLang** 6bbd0ef | trn3, TP=16 on 4 devices | text, random 512 tokens | - | **64 ms** | | | |
| vLLM + vllm-neuron | trn3, TP=16 on 4 devices | image | 0.311 s | 0.384 s | 111.77 tok/s | 2.67 s | POPE F1 85.87 |
| **SGLang** fb5c50b | trn3, TP=16 on 4 devices | image | **0.058 s** | **0.144 s** | **154.37 tok/s** | **1.80 s** | POPE F1 **86.49** |
| vLLM + vllm-neuron | trn3, TP=16 on 4 devices | 12-frame clip | 0.479 s | 0.552 s | 111.73 tok/s | 2.84 s | answer check pass |
| **SGLang** fb5c50b | trn3, TP=16 on 4 devices | 12-frame clip | **0.113 s** | **0.262 s** | **153.65 tok/s** | **1.92 s** | answer check pass |
| vLLM + vllm-neuron | trn2, TP=8 on 2 devices | text | - | **0.186 s** | 66.30 tok/s | 4.03 s | GSM8K 0.95 |
| **SGLang + sglang-neuron** | trn2, TP=8 on 2 devices | text | - | 0.212 s | **70.75 tok/s** | **3.82 s** | GSM8K **0.99** |

The trn2 rows are the earlier text-only builds ([results](../results/sglang-text-trn2/README.md); SDK 2.33, sglang-neuron `muse-glimmer-text` with the decode
attention kernel). Image and clip rows: one 352x208 JPEG or a 12-frame 16 fps 352x208 mp4 per request, the question
lbw-web's describe call sends, 256 tokens; vision time is the first token with the media minus the first token of a
text prompt of the same length. The text row is `sglang_text_client.py` (the blog's prompt, median of 3 warm runs);
the random-512 row is the one-user cell of the load table. Both stacks give the same answers: "A solitary tree stands in a lake before mountains
under blue sky." and "White cat wearing tortoise sunglasses by the ocean."

</details>

- **One model port per stack, all three inputs.** The same plain-PyTorch Muse-Glimmer decoder runs in both, each joining
  as its framework's own plugin package, with vLLM and SGLang themselves unmodified. On SGLang the vision tower is a
  set of compiled graphs of its own, one per fixed input shape, split over the 16 ranks.
- **One fix, both stacks.** Our first port read the paged KV cache with an indexed gather that is slow on Trainium. A
  one-hot matmul in its place made decode 4.8× faster on vLLM and 7.1× faster on SGLang, with the same accuracy.
- **One kernel, 56% more on SGLang.** The same decoder code ran 25% slower on SGLang than on vLLM. A device profile
  found that its K/V write copied each layer's 2 MB cache slice to store one token. Moving the decode attention to
  nkilib's `attention_block_tkg` kernel, which writes one slot in place, took SGLang from 44.64 to 69.61 tok/s, with
  GSM8K at 0.99. Ported to vLLM, the same kernel took it from 60.16 to 66.59 tok/s.
- **Then the decode step itself.** On trn3 a run of profile-guided changes, all opt-in flags of the one build, took
  SGLang's one-request decode from 118.83 to 161.69 tok/s ([ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md)): the LM head stored in its matmul layout, the input norm
  and the output store inside the attention kernel, the two cores of each device splitting the attention by head,
  and the norm, residual add and the whole MLP of a layer in one NKI kernel (section 5).
- **Head to head, SGLang leads.** On trn3, SGLang decodes 43% faster for text (161.69 against 112.85 tok/s) and 38%
  faster with an image or a clip (154.37 and 153.65 against 111.77 and 111.73), on the same node.
- **Native PyTorch too.** The upstream Hugging Face code runs on TorchNeuron with `torch.compile(fullgraph=True)`:
  15.2 tok/s on trn3 at TP=2, with text, image and video.

Both stacks ran on the same node, with the same device claim and the same clients; every number links to the job or
log that produced it.

**Under load, the lead grows.** With more users on one server, SGLang serves more tokens per second at every load we
ran, for every input: 43% more text tokens at 32 users (1,311 against 917 tokens per second), 2.9 times the image
tokens (1,320 against 448) and 2.8 times the clip tokens (1,011 against 364). Each user also gets faster answers and
an earlier first token. GSM8K is 0.97-0.98 for SGLang and 0.97-0.99 for vLLM at 1 to 32 users, a tie within noise.

![Total tokens per second against tokens per second per user, text, SGLang and vLLM on trn3](figures/sglang-vs-vllm-load.svg)

![Total tokens per second against tokens per second per user, image and clip, SGLang and vLLM on trn3](figures/sglang-vs-vllm-load-media.svg)

<details><summary>Load numbers</summary>

trn3, TP=16 on 4 devices, one node, both stacks. Text: 512-token prompt, 256-token answer, 4×C requests with at most
C in flight (`sglang.bench_serving` and `vllm bench serve`, random tokens); tokens per second per user is 1000 / the
median time per output token. Image and clip: 4×C unique requests (no prefix or encoder cache hit), at most C in
flight, 256 tokens (`scripts/muse_bench.py`); per user is the median decode speed. Cells are SGLang / vLLM
([results](../results/trn3-text-image-video/README.md), [vLLM log](../results/trn3-text-image-video/raw/mg-blog-vllm.log)). vLLM, and SGLang's totals, per-user speeds, image
and clip, ran with one server per C, built for C sequences; SGLang's are from fb5c50b
([log](../results/trn3-text-image-video/raw/mg-blog-sglang.log)). The text first token is SGLang at 6bbd0ef with the prefill fix, from one server
built for 1 to 32 users (decode graphs 1, 2, 4, 8, 16, 32; 32,768-token pool; [ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md), "Same config without packing").

| Users at once (C) | Text total tok/s | Text tok/s per user | Text first token (SGLang 6bbd0ef) | Image total tok/s | Image first token | Clip total tok/s | Clip first token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 145 / 108 (+34%) | 154 / 112 | 64 / 80 ms | 142 / 96 | 0.14 / 0.38 s | 133 / 90 | 0.26 / 0.55 s |
| 2 | 200 / 179 (+12%) | 106 / 94 | 87 / 131 ms | 202 / 148 | 0.15 / 0.57 s | 190 / 136 | 0.27 / 0.81 s |
| 4 | 364 / 313 (+16%) | 100 / 83 | 158 / 207 ms | 369 / 230 | 0.23 / 0.95 s | 335 / 204 | 0.40 / 1.32 s |
| 8 | 629 / 498 (+26%) | 90 / 68 | 253 / 372 ms | 640 / 317 | 0.40 / 1.69 s | 555 / 271 | 0.68 / 2.34 s |
| 16 | 921 / 716 (+29%) | 70 / 51 | 453 / 715 ms | 942 / 393 | 0.77 / 3.22 s | 773 / 325 | 1.25 / 4.40 s |
| 32 | 1311 / 917 (+43%) | 54 / 35 | 906 / 1546 ms | 1320 / 448 | 1.50 / 6.37 s | 1011 / 364 | 2.51 / 8.60 s |

At fb5c50b, before the prefill fix, SGLang's text first token was 106, 142, 258, 428, 770 and 1,509 ms; vLLM was
ahead at 1 to 16 users. The fix is in section 5.

With media the gap is widest. Each new request's vision tower and prefill pause the streams already decoding, on both
stacks, and SGLang's tower takes about a fifth of vLLM's time.

</details>

## Introduction

Muse-Glimmer-30B is a 30B vision-language model: text, image and video in, text out. We run it on AWS Trainium three
ways, each with the platform's native pieces: the Hugging Face model code on **TorchNeuron** (native PyTorch for
Trainium), **vLLM** through its Neuron plugin `vllm-neuron`, and **SGLang** through its Neuron plugin `sglang-neuron`.
This post shows how each path works, how we found the bottlenecks in our model port, and how to reproduce every number.

## How it works

![Three software stacks on Trainium](figures/stacks.svg)

**Figure 1.** The three stacks. Blue boxes are the plugin packages that carry Muse-Glimmer; everything else ships as is.

- **Native PyTorch.** TorchNeuron is the PyTorch backend for Trainium (`torch-neuronx`). The Hugging Face model runs on
  device `neuron`; `torch.compile(backend="neuron", fullgraph=True)` turns prefill and decode into two Neuron programs
  (NEFFs).
- **vLLM.** vllm-neuron is vLLM's out-of-tree platform plugin, on `libtorch-neuronx-lite`. A model is a contrib package
  with a `vllm.general_plugins` entry point that registers it in every vLLM process; vLLM's scheduler, paged KV cache
  and OpenAI server stay unchanged. The plugin compiles one graph per shape bucket at startup.
- **SGLang.** sglang-neuron is SGLang's platform plugin (`SGLANG_PLATFORM=neuron`), on TorchNeuron. A model is a
  package under `sglang_neuron/models/` plus one catalog entry; the platform points SGLang's model registry at it. Its
  graph runner compiles and warms every prefill and decode shape at startup, so the server never compiles while it
  serves.

In both serving ports the model is a graph module whose forward takes the step's token ids, positions and per-layer
paged-cache metadata (block table, slot mapping), and writes the step's K/V into the pool in place.

## Feature and model coverage

| | Native PyTorch | vLLM + vllm-neuron | SGLang + sglang-neuron |
| --- | --- | --- | --- |
| Text | yes | yes | yes |
| Image | yes | yes (one per prompt) | yes (one per prompt; fixed shapes 448x448, 644x476, 476x672) |
| Video | yes | yes (one per prompt) | yes (one per prompt; 8 frames at 480x368) |
| Tensor parallel | TP=2 (stock TP plan, 2 KV heads) | TP=8 and TP=16 measured (KV heads replicated) | TP=8 and TP=16 measured (KV heads replicated; vision tower split over the ranks) |
| Reasoning split | n/a | `--reasoning-parser muse_glimmer` | `--reasoning-parser muse` |
| Compile | `torch.compile` fullgraph | shape buckets at startup | every shape at startup, vision graphs included |
| Where the code lives | this repo (`run_muse_glimmer.py`, `muse_compile.py`) | vllm-project/vllm-neuron `contrib/models/muse_glimmer` | yahavb/sglang-neuron [`muse-glimmer-vision`](https://github.com/yahavb/sglang-neuron/tree/muse-glimmer-vision) (PR [sgl-project/sglang-neuron#46](https://github.com/sgl-project/sglang-neuron/pull/46)) |

## 1. Architecture and workloads

| Property | Value |
| --- | --- |
| Decoder | 52 layers, hidden 6656, SwiGLU MLP 19968, vocabulary 202048 |
| Attention | 32 query heads, 2 KV heads, head dim 128; layers repeat [sliding, sliding, sliding, full] |
| Sliding layers | 2048-token window, RoPE (theta 500000) |
| Full layers | no position encoding (NoPE) |
| Vision | a ViT tower and adapter; images and videos become tokens in the prompt |

The model has details a serving port must reproduce exactly: a weight-less RMSNorm after the embedding, four centered
RMSNorms per layer (`x * (1 + w)`, two with eps 1e-8), a gated attention output
(`o_proj(attn * sigmoid(gate_proj(x)))`), a weight-less Q/K RMSNorm with the softmax scale (`3.87 / sqrt(128)`) folded
into Q, and soft-capped logits (`20 * tanh(logits * 0.196 / 20)`). Both serving ports use the same plain-PyTorch
decoder for this; only the stack around it differs.

**Workload.** One request at a time, greedy, context 2048. Latency: the prompt "Explain quantum computing in simple
terms." (63 tokens) with a 256-token answer, median of three warm runs. Accuracy: the first 100 GSM8K test questions,
5-shot, with SGLang's few-shot GSM8K prompts sent to `/v1/completions` on both servers
([`scripts/gsm8k_openai.py`](../scripts/gsm8k_openai.py)), plus two known-answer prompts (17 × 23 = 391; the capital of
France) and a determinism check (the same prompt four times must give the same answer). Image and video
([`scripts/muse_bench.py`](../scripts/muse_bench.py)): the request lbw-web's describe call sends (system "Reasoning
strength: low", the media, "In at most 12 words, what do you see?"), with a 352x208 JPEG of a lake or a 12-frame
16 fps 352x208 mp4 of a cat ([`bench_inputs/`](../bench_inputs)), 256 tokens; every timed request is unique (a nonce
and a 2x2 marker pixel block), so no prefix or encoder cache can hit. Their accuracy: the answers against HF eager
([`scripts/muse_gate.py`](../scripts/muse_gate.py), [`scripts/muse_eager_ref.py`](../scripts/muse_eager_ref.py)) and
200 POPE questions, 100 yes and 100 adversarial no ([`scripts/pope_subset.py`](../scripts/pope_subset.py)).

## 2. Three native paths

### Native PyTorch: TorchNeuron

TorchNeuron registers Trainium as a PyTorch device, so the `transformers` code runs as is, eager or under
`torch.compile(backend="neuron", fullgraph=True)`. Getting to zero graph breaks took three changes, all in
[`muse_compile.py`](../muse_compile.py):

- **Text decoder.** The stock sliding-window cache keeps a Python-int length and recompiles every step. Every layer uses a
  full-length `StaticLayer` instead, and the sliding mask enforces the window: two graphs, prefill and decode.
- **Vision tower.** Its 20 graph breaks all come from grid bookkeeping on the host (`.tolist()`, data-dependent shapes).
  We precompute that metadata on the host and run window attention as one SDPA call under a block-diagonal mask
  (fp32-equivalent to stock within 2.6e-6).
- **Tensor parallel.** We create the process group without `device_id`, since `DeviceMesh` otherwise calls `split_group`,
  which the Neuron backend does not support. With 2 KV heads the stock TP plan stops at TP=2.

| Rung (trn3, TP=2, 256 tokens) | Decode |
| --- | --- |
| text, eager | 3.3 tok/s |
| text, `fullgraph=True` | 15.2 tok/s |
| image, text and vision compiled | 15.3 tok/s |
| video, text and vision compiled | 15.1 tok/s |

Source: [RESULTS.md](../RESULTS.md). This path is the reference: it is the upstream model code, and the serving ports
are checked against its math.

### vLLM: the vllm-neuron contrib model

vllm-neuron is vLLM's out-of-tree platform plugin for Trainium. Muse-Glimmer is a contrib model in
[vllm-project/vllm-neuron](https://github.com/vllm-project/vllm-neuron) (`contrib/models/muse_glimmer`, with a
tutorial). It is a pip package that registers itself in every vLLM process through vLLM's `vllm.general_plugins` entry
point, and serves text, image and video (one image or one video per prompt). Three settings each cost a run to find:
`VLLM_NEURON_BACKEND=neuron_native` (required on the 0.29 image), `NEURON_LOGICAL_NC_CONFIG` equal to the logical core
size the devices are claimed with (vllm-neuron writes 1 when it is unset), and `--reasoning-parser muse_glimmer`, which
splits the reasoning channel from the answer.

### SGLang: a new sglang-neuron model package

sglang-neuron is SGLang's platform plugin for Trainium, built on TorchNeuron. SGLang keeps its own launcher, scheduler
and API; the plugin supplies the device, KV pool, graph runner and models. SGLang already knows the checkpoint: its
config class and the `muse` reasoning parser. The port is one package, `sglang_neuron/models/muse_glimmer`, and one
catalog entry, on [yahavb/sglang-neuron `muse-glimmer-vision`](https://github.com/yahavb/sglang-neuron/tree/muse-glimmer-vision)
(PR [sgl-project/sglang-neuron#46](https://github.com/sgl-project/sglang-neuron/pull/46); the first, text-only port is
on `muse-glimmer-text`, [patch](../patches/sglang-neuron-muse-glimmer.patch)). The decoder is in `graph.py`, the vision
tower in `vision.py` and the media preprocessing in `media.py`. Two lessons from bring-up: the plugin refuses any
environment variable starting with `SGLANG_NEURON_` that it does not read, and the image's copy of the plugin must be
uninstalled before an editable install, or both copies register SGLang hooks.

How image and video work:

- **Fixed shapes.** Every input is resized to a shape the server compiled for, so each one is one static graph. An
  image goes to the closest of 448x448, 644x476 and 476x672 by aspect ratio (391 embeddings at 644x476); a video is cut
  to 8 frames (`np.linspace(0, n - 1, 8)`) at 480x368 (grid [4, 20, 26], 520 embeddings), with the real timestamps.
  These are the vLLM port's shapes and frame pick, so both stacks see the same pixels and the same prompt
  (`MUSE_GLIMMER_IMAGE_SHAPES=644x476` serves only the landscape shape, which all our inputs use).
- **Video through the transformers processor.** SGLang's own Muse-Glimmer processor takes images only and writes no
  image start and end tokens, so the plugin uses the transformers `MuseGlimmerProcessor`, as vLLM does. The Neuron
  image has neither torchcodec nor decord; the plugin decodes the mp4 with PyAV.
- **Vision tower graphs.** The tower, adapter and projection compile as their own graphs, one per served shape, from
  the fullgraph form of `muse_compile.py`: the grid bookkeeping is computed once per shape on the host and the window
  attention is one SDPA under a block-diagonal mask. The tower runs once per item, and its rows are cached by the
  item's hash for the prompt's later chunks.
- **Tensor-parallel tower.** With `MUSE_GLIMMER_VISION_TP=1` the tower's 50 layers are split over the 16 ranks (one
  attention head a rank, the MLP by columns and rows, two all-reduces a layer). The image tower falls from 184-218 ms
  whole on one rank to 38-40 ms, the clip from 288-312 ms to 46 ms ([ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md)). vLLM runs the tower whole on every rank.
- **Embedding prefill.** The prefill graph takes the token ids and the tower's rows, and the rows replace the media
  tokens in the prompt's embedding before the first layer. Text, image and video share the prefill and decode graphs;
  a media prefill runs one request a forward.

The gate for each change was the eager model: the server's greedy reply was fed through HF bf16 eager and checked
token by token (section 6).

## 3. Finding the bottleneck

Our first port decoded at 12.38 tok/s on vLLM and 6.27 tok/s on SGLang. Both stacks ran the same Muse-Glimmer decoder
code, so we profiled that code rather than the stacks.

**The device was busy the whole time.** We captured SGLang's system trace with `/start_profile` (activity `NEURON`).
It showed one decode program per token, running back to back: 161.3 ms per execution, 161.3 ms start to start, with
no host gaps. The step's 106 collectives took 1.5 ms of that. So the time was spent inside the compiled program.

**The cost grew with the KV pool.** By default SGLang sizes its pool to fill the memory left after the weights:
305K tokens (7.56 GB per rank). vLLM's job holds 16,384 tokens (512 blocks of 32). With `--max-total-tokens 16384`,
SGLang decoded at 11.18 tok/s, byte-identical answers. Something in the step scaled with the size of the cache it read.

**The device profile named it.** We captured two decode steps with the plugin's serve-window profile
(`SGLANG_NEURON_PROFILE_SERVE_RANKS=0`) and broke the instruction table down by engine and source line. It reported
91 ms per step, and GpSimd was the busiest engine at 51% of the window. Its top lines were the two KV gathers,
`self.k_cache[block_table]` and `self.v_cache[block_table]`: **at least 95 ms of GpSimd time over the two steps**, plus
matching copy and transpose instructions on the scalar, vector and tensor engines. On Trainium a gather through a
runtime block table runs as software-generated dynamic DMA (the `DMA_DIRECT2D` instructions on GpSimd in the profile).

## 4. The one-hot KV gather

Each row's pages can be selected with a matmul instead of an index:

```python
# before: dynamic DMA through the block table
kc = k_cache[table].permute(0, 2, 1, 3, 4).reshape(B, 1, nblk * page, d)

# after: static reads of the whole pool and a small tensor-engine matmul
onehot = (table.unsqueeze(-1) == torch.arange(pages).view(1, 1, pages)).to(torch.bfloat16)  # [B, nblk, pages]
kc = (onehot @ k_cache.view(pages, page * d)).view(B, 1, nblk * page, d)
```

Every output element is a single `1 * x` term. The pool starts as zeros and only ever holds finite K/V, so the other
terms are exact zeros, and the matmul picks out the same bf16 values in the same order. The cost moves from tiny,
irregular DMAs to one sequential read of the pool: 2 × 4.2 MB per layer at a 16K-token pool. The tensor engine has
spare capacity for the extra matmul. It is opt-in (`MUSE_GLIMMER_KV_ONEHOT_GATHER=1`) in both ports. For vLLM it is a
[30-line patch to the public contrib model](../patches/vllm-neuron-muse-glimmer-onehot-kv-gather.patch).

SGLang, cumulative (trn2, TP=8; [results](../results/sglang-text-trn2/README.md)):

| Configuration | Time to first token | Decode | 256-token answer | GSM8K (100) |
| --- | --- | --- | --- | --- |
| our first Muse-Glimmer port, default pool (305K tokens) | 0.642 s | 6.27 tok/s | 41.29 s | not run |
| + KV pool of 16,384 tokens | 0.428 s | 11.18 tok/s | 23.24 s | 0.97\* |
| **+ one-hot KV gather** | **0.241 s** | **44.64 tok/s** | **5.95 s** | **0.98** |

vLLM (same node and settings):

| Configuration | Time to first token | Decode | 256-token answer | GSM8K (100) |
| --- | --- | --- | --- | --- |
| our first Muse-Glimmer port | 0.390 s | 12.38 tok/s | 20.98 s | 0.96 |
| **+ one-hot KV gather** | **0.193 s** | **59.81 tok/s** | **4.46 s** | **0.95** |

\* measured with SGLang's own `python3 -m sglang.test.few_shot_gsm8k` (same prompts, native `/generate`). The one-hot
build scored 0.98 on both clients.

The time to first token also halved. The prefill reads its cached prefix through the same gather, which is the likely
reason; we did not profile the prefill separately.

## 5. The decode attention kernel (SGLang)

With the one-hot gather in both ports, the same decoder code still decoded 25% slower on SGLang (44.64 tok/s) than on
vLLM (59.81 tok/s). We profiled SGLang's decode again to find out why.

**Where the time went.** One decode step took 22.9 ms on the device, back to back with the next, so the host was not
the limit. Splitting one step's instructions by source line (rank 0, one physical core):

| Where | Time per step |
| --- | --- |
| MLP weight matmuls | 5.6 ms |
| semaphore waits (no source line) | 3.4 ms |
| K/V cache write | 2.4 ms |
| one-hot gather | 1.8 ms |
| compiler transposes | 1.1 ms |

The K/V write was the surprise. `k_cache[slots // bs, :, slots % bs] = k` stores one token per layer, but the
compiled program copied the layer's whole 2 MB cache slice out and back for each of K and V (DMAs of 32 x 64 KB on
GpSimd's software queue). Each physical core moved 4.6 GB per step, against 3.4 GB for its share of the weights.

**The fix.** sglang-neuron already runs its dense models' decode through nkilib's `attention_block_tkg`: one kernel
call per layer for the QKV projection, the Q/K RMSNorm, RoPE, attention over the row's pages, and a K/V write of one
slot in place. Muse-Glimmer fits it with three choices:

- the Q/K norm is weight-less, so both gammas are ones and the softmax scale (`3.87 / sqrt(128)`) is the kernel's
  `softmax_scale`;
- the NoPE layers pass no RoPE tables, and the sliding layers mask their window with `swa_start_pos_ids`;
- the kernel returns the attention without its output projection (`W_out=None`), so the gate
  (`attn * sigmoid(gate_proj(x))`) and `o_proj` stay in PyTorch.

It is opt-in (`MUSE_GLIMMER_TKG_ATTN=1`, sglang-neuron
[266a248](https://github.com/yahavb/sglang-neuron/commit/266a248)). After it, a step takes 14.6 ms and each physical
core moves 3.4 GB, about the weights alone. The kernel computes in its own precision, so it is not bit-exact. The
known-answer prompts are unchanged, the free-text answer reads coherently and is identical over four runs, and GSM8K
went from 0.98 to 0.99.

With the kernel in, compiling with `--model-type=transformer` (vLLM Neuron's setting) adds 5% with byte-identical
answers. On the first port this setting showed no gain (section 7), because the gather hid it.

SGLang, cumulative (same node and settings):

| Configuration | Time to first token | Decode | 256-token answer | GSM8K (100) |
| --- | --- | --- | --- | --- |
| one-hot KV gather (section 4) | 0.241 s | 44.64 tok/s | 5.95 s | 0.98 |
| + `MUSE_GLIMMER_TKG_ATTN=1` | 0.217 s | 66.40 tok/s | 4.06 s | 0.98 |
| **+ `--model-type=transformer`** | **0.209 s** | **69.61 tok/s** | **3.87 s** | **0.99** |

### On trn3: the rest of the decode step

At TP=16 on trn3 this build decoded 118.83 tok/s, a third of the weight-streaming ceiling (3.3 GB of weights a rank,
about 2.8 ms a step at the measured HBM rate, 3.9 ms with the 105 all-reduces one after the other). The device profile
of one step (rank 0, 8.6 ms) showed the weights were not the limit: by 32 us into a layer the next MLP was already in
SBUF. A layer was a serial chain of small waits. Each fix below is an opt-in flag of the same build, kept only if the
server's replies still matched HF bf16 eager token for token, apart from near ties (section 6), and measured on one
trn3 node, one request, 256 tokens (each row with its gate in the build's [ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md)):

| Flag (cumulative) | What it changes | Decode |
| --- | --- | --- |
| the decode attention kernel (above) | | 117.4 tok/s |
| `MUSE_GLIMMER_LM_HEAD_IN_OUT` | the LM head shard stored as [H, V/tp]: the compiler had transposed the whole shard every step (368 to 182 us) | 119.3 |
| `MUSE_GLIMMER_TKG_FUSED_NORM` | the layer's input norm inside the attention kernel | 120.6 |
| `MUSE_GLIMMER_TKG_SB_OUT` | the kernel's output stored as whole rows, not one 4-byte DMA descriptor per element (11.5 us a layer) | 128.3 |
| `MUSE_GLIMMER_MLP_SPLIT` | gate and up as two matmuls, so each physical core holds the columns it multiplies (no core-to-core copy before silu) | 132.6 |
| `MUSE_GLIMMER_NORM_ADD`, `MUSE_GLIMMER_NORM_ATTN` | after each all-reduce, one NKI kernel for the norm, the residual add and the next norm, and with the next attention | 135.3 |
| `MUSE_GLIMMER_TKG_HEADSPLIT` | the two physical cores split the attention kernel by query head, with no partial-sum exchange | 137.4 |
| `MUSE_GLIMMER_HS_OPROJ` | the output gate and o_proj inside the head-split kernel (about 15 us a layer of waiting gone) | 154.9 |
| `MUSE_GLIMMER_MLP_KERN` | the norm-add and the whole MLP in one NKI kernel, the two cores' partial sums added in SBUF | 159.9 |

The one-row decode graph runs all of them; the graphs for more rows keep the graph's own norms, o_proj and MLP,
which were faster there. `MUSE_GLIMMER_PREFILL_BUCKETS=128,512` adds prefill graphs below the 1024-token chunk, so a
short prompt no longer runs padded to 1024 tokens: the one-request text first token fell from 0.099 to 0.053 s ([ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md)).
That still left a 512-token prompt behind vLLM at 1 to 16 users: it ran the 1024 graph, and the prefill's attention
read the whole block table, 24 pages of K and V a layer, though a first chunk has no prior. Commit 6bbd0ef adds
buckets every 128 tokens up to 896 and `MUSE_GLIMMER_PREFILL_FRESH=2`, where a first chunk's graph reads no prior at
all (block-diagonal attention over the chunk; the dropped columns were exact zeros after the softmax). A 530-token
prompt now runs the 640 graph in about 63 ms on the device. The median first token at 1, 2, 4, 8, 16 and 32 users
went from 106, 142, 258, 428, 770 and 1,509 ms to 64, 87, 158, 253, 453 and 906 ms, ahead of vLLM at every load. The
eager gate still passes: clip 71 of 72 tokens, image 99 of 99, text 105 of 106, each miss a near tie ([ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md)). The
device step (offline profile of rank 0) is now about 5.9 ms against the ~3.9 ms floor; the rest is the two
all-reduces (about 28 us a layer) and the MLP's 25 MB a physical core.

### What a decode step looks like on trn3

**The Neuron tools show where the remaining time is, and that it is weight reads, not math.** Each decode step
reads about **3.7 GB per rank** (one rank's share of the 30B weights in bf16). At the memory speed one rank gets, that
read alone takes about **2.8 ms**; with the step's all-reduces the floor is about **3.9 ms**. A step takes **6.6 ms**.
So the ceiling, and how far the step is from it, can be read straight off the profile.

That also tells you where the next win is. **Smaller weights, such as 8-bit instead of 16-bit, cut the bytes read
per step and speed up decode directly. Faster math would not help:** the matmul and elementwise work already runs in
fused kernels (sections 4 and 5) and keeps every engine busy for the whole step.

The profile below covers four decode steps at the shipped build (6bbd0ef, one user, rank 0, TP16 on 4 devices),
opened in Perfetto. Read each step left to right: every engine is busy from the start of the step to its end, with no
idle gaps inside it. The shaded band after the first step is the profiler waiting to record the next step. It is not
part of decode and costs the model nothing; in normal serving the steps run back to back, as the last three do.

![Four decode steps on trn3, all engines](figures/profile-decode-overview.png)

The Tensor and TensorMatrix rows are long solid bars: each matmul waits on its weights as they stream in. Over the
four steps DMA was busy 21.2 ms against 11.8 ms for the Tensor engine, GpSimd 14.2 ms, the all-reduces 6.8 ms and
the Vector engine 6.3 ms. DMA moved 14.7 GB, the 3.7 GB a step above. Profiling slows a step to about 8.1 ms, so read
these as shares of the step, not as speeds.
([summary](../results/trn3-text-image-video/profile/summary.txt),
[summary JSON](../results/trn3-text-image-video/profile/decode_summary.json))

![Tensor and TensorMatrix engines across the four steps](figures/profile-decode-tensor.png)

## 6. End-to-end results

![Decode speed of Muse-Glimmer-30B text on trn2 at TP=8, before and with the one-hot KV gather](figures/decode-speed-trn2.svg)

**Figure 2.** Decode tokens per second of our Muse-Glimmer port, first version and with the one-hot KV gather, one
request with a 256-token greedy answer, trn2, TP=8 on 2 devices (LNC2). vLLM 12.38 → 59.81, SGLang 6.27 → 44.64.

| Server | Time to first token | Decode | 256-token answer | GSM8K (100) |
| --- | --- | --- | --- | --- |
| vLLM + vllm-neuron, one-hot gather | 0.193 s | 59.81 tok/s | 4.46 s | 0.95 |
| SGLang + sglang-neuron, one-hot gather | 0.241 s | 44.64 tok/s | 5.95 s | 0.98 |
| SGLang + sglang-neuron, decode attention kernel | 0.209 s | 69.61 tok/s | 3.87 s | 0.99 |

These rows compare the ports as they stood in section 5, before the kernel reached vLLM. With the kernel (and the K/V
write in it) in both ports, SGLang decoded 7% faster on trn2 (70.75 against 66.30 tok/s) and 8% faster on trn3 at
TP=16 (118.83 against 110.14 tok/s; [results](../results/sglang-text-trn2/README.md)). With the trn3 decode work and image and video in the same build, it decodes 43%
faster for text and 38% faster with an image or a clip; see the TL;DR table.

**Image and video against eager.** Before timing, each server answered the fixed image and clip greedily, without the
reasoning parser, 128 tokens, twice; the HF bf16 eager model (CPU) was then fed each reply and checked where the
reply's token is its own top-1. Both stacks repeat their replies exactly and give the same final answers. Image: both stacks give the same reply, and eager agrees on 108 of its 109 tokens; the one miss is a near tie (gap 0.25 in log-probability). Clip: SGLang 72 of 72, vLLM 72 of 73 (one near tie, gap 0.06) ([SGLang image](../results/trn3-text-image-video/raw/sglang/score_image.json), [clip](../results/trn3-text-image-video/raw/sglang/score_video.json); [vLLM image](../results/trn3-text-image-video/raw/vllm/score_image.json), [clip](../results/trn3-text-image-video/raw/vllm/score_video.json)).
POPE (200 questions): SGLang F1 86.49, accuracy 87.5; vLLM F1 85.87, accuracy 87.0 ([SGLang](../results/trn3-text-image-video/raw/sglang/pope.txt), [vLLM](../results/trn3-text-image-video/raw/vllm/pope.txt)).
SGLang is ahead on POPE by 1 of 200 answers in accuracy. The SGLang scores are fb5c50b; vLLM's rerun gave the same
gate replies as the scored ones ([gate](../results/trn3-text-image-video/raw/vllm/gate.json)).

**GSM8K (100 questions, 5-shot) is a tie within noise.** With the blog's rule (the last integer of the answer),
SGLang fb5c50b scores 0.98, 0.97, 0.97 and 0.97 at 1, 8, 16 and 32 users, and vLLM 0.97, 0.98, 0.98 and 0.99
([SGLang](../results/trn3-text-image-video/raw/sglang/gsm8k_c1.txt), [8](../results/trn3-text-image-video/raw/sglang/gsm8k_c8.txt), [16](../results/trn3-text-image-video/raw/sglang/gsm8k_c16.txt),
[32](../results/trn3-text-image-video/raw/sglang/gsm8k_c32.txt); [vLLM](../results/trn3-text-image-video/raw/vllm/gsm8k_c1.json), [8](../results/trn3-text-image-video/raw/vllm/gsm8k_c8.json),
[16](../results/trn3-text-image-video/raw/vllm/gsm8k_c16.json), [32](../results/trn3-text-image-video/raw/vllm/gsm8k_c32.json)). Every cell is within 2 questions. SGLang's extra
miss at 8 to 32 users is question 78, which ends "#### 6.00": right, but the last integer is 0. A rule that reads
decimals, applied to every saved answer text (vLLM at all four counts; SGLang one at a time and with 8 in flight,
[1](../results/trn3-text-image-video/raw/sglang/gsm8k_trace_p1.json), [8](../results/trn3-text-image-video/raw/sglang/gsm8k_trace_p8.json)), gives SGLang 0.98 and 0.98 and leaves
vLLM's scores unchanged. One at a time and with 8 in flight, SGLang's answers differ on 7 questions; at the first
different token of each, HF eager gives both choices the same log-probability ([gap](../results/trn3-text-image-video/raw/sglang/gsm8k_eager_gap.json)),
so batching breaks exact ties either way.

Accuracy held. The known-answer prompts are identical on every build. GSM8K stays between 0.95 and 0.99, where one
question is 0.01. Every kept build gives the same answer to the same prompt on each of four runs. Long answers do not
match byte for byte across builds and stacks. The one-hot build's reasoning differs from the gather build's from
character 144, and vLLM and SGLang differ from each other from character 317; the kernel build's differs again. All of
them read coherently.

## 7. What did not work

| Idea | Result | Why we dropped it |
| --- | --- | --- |
| `--model-type=transformer` (vLLM's compile setting) on SGLang's first port | 6.16 vs 6.27 tok/s | no gain, and greedy repeats stopped matching (it helps once the gather is fixed, section 5) |
| K/V write as rows of a `[slots, d]` view | 6.25 (big pool), 11.11 (16K) tok/s | no change; warm-up's in-place check showed the write was not copied |
| gather pages with `index_select` on `[pages, page*d]` | 10.92 vs 11.18 tok/s | still a dynamic gather |
| attend over the whole pool, mask by the block table's inverse | 50.25 tok/s | the answer depended on where a request's pages sat in the pool |
| static DMA for the weights (`--internal-disable-dge-levels=io`), one-hot build with the transformer model type | 37.62 vs 45.68 tok/s | slower |
| GQA as one matmul, masks built once per step, fused QKV and gate weights | 45.20 vs 44.64 tok/s | small, and the answer changed |

The last one was the fastest. It summed the softmax in pool order, so the first run of a prompt and a run that reused
cached prefix pages gave different text. The one-hot gather keeps the token order and gives up 11% of that speed.

On trn3, after the decode attention kernel (section 5; one request, 256 tokens, the device step from offline profiles
of rank 0; every row in the [ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md)):

| Idea | Result | Why we dropped it |
| --- | --- | --- |
| the KV pool size as the decode's cost (one run at 32,768 tokens read 72.4 tok/s) | 117.5 tok/s at 16,384 and at 32,768; device step 8.61 / 8.48 ms | did not reproduce; likely other CPU work on the node then |
| weights on static DMA, off GpSimd (`--internal-disable-dge-levels=io`) | device step 8.27 → 8.45 ms, serving 79-92 tok/s | the runtime patches descriptors each call |
| nkilib's MLP decode kernel at this shard | 81.7 us a layer against ~50 us for the graph's matmuls | slower |
| QKV projection outside the attention kernel, so the compiler can prefetch it | 118.8 vs 120.6 tok/s | the extra HBM round trip costs more |
| the norms' cross-partition sums as a ones matmul | 127.7 vs 128.3 tok/s | no gain |
| down projection as a batch of two over the core halves | 127.3 vs 131.9 tok/s | the compiler still copies between the cores |
| 14 compiler options that move or reorder DMAs (prefetch, QoS, ordering, descriptor reuse, ...) | 7.75-7.83 ms against 7.76 | noise |
| the norm-add kernel on the 6-row graph | 6 streams lost 4-7% | its per-partition DMAs cost more than they save; one-row graphs only |
| DMA priority classes, spill reloads on software DGE | 7.37-7.63 ms against 7.38-7.48 | no gain or worse |
| the platform's attention patches (hardware DGE, I-column QKV tiling, no core split) | up to 4% slower | slower |
| the K/V write as the wait after the head-split kernel (ceiling test with no write) | 136.6 vs 136.9 tok/s | the wait is the cores' end-of-kernel barrier |
| the two cores' partial sums as two rows of the all-reduce | 140.9 tok/s, all-reduce 8.4 → 14.4 us a layer | replaced by the in-kernel sum (154.9) |
| the cores' exchange on the DMA rings instead of GpSimd | 6.19 vs 5.92 ms | slower |
| the norms of the 6- and 13-row graphs in one kernel | 13 streams 83.9-84.7 vs 87.3 tok/s per stream | its scale loads queue behind the weight loads |
| runtime collective settings (QoS levels, mesh, kangaring, packet size) | 5.865-5.894 vs 5.892 ms | no effect |

## 8. Future directions

- **The rest of the decode step.** On trn3 the step is about 5.9 ms against a ~3.9 ms floor ([ledger](../results/trn3-text-image-video/sglang-neuron-ledger.md)). The two all-reduces take
  about 28 us a layer, partly skew between ranks, and the MLP 52 us for its 25 MB a physical core.
- **Graphs for more rows.** The one-row decode graph has every kernel above; the graphs for 6 to 32 rows keep the
  graph's own norms, o_proj and MLP, which is why one user gets 154-162 tok/s and two users 105-107 each.
- **Packed prefill.** SGLang still prefills one request a forward; vLLM packs waiting prompts. Packing text prefills
  (`MUSE_GLIMMER_PACK_BUCKETS`) is in 6bbd0ef, opt-in; it gave no clear gain at 1 to 32 users and is left off.
- **The kernels on vLLM.** The vLLM port could run the same head-split attention and MLP kernels.
- **Accuracy at full scale.** GSM8K on all 1,319 questions and the full POPE set would separate the servers beyond
  a few questions.

## 9. Takeaways

- Profile before you optimize. The system trace ruled out host overhead and collectives in one capture, and the device
  profile named the single source line.
- On Trainium, gathers through a runtime index are expensive. When the source is small, a one-hot matmul over the whole
  source swaps irregular DMA for sequential reads and spare tensor-engine work, and stays exact.
- A one-token write can cost a whole-buffer copy. Read the DMA sizes in the profile, not just the source line.
- Reuse the platform's kernels. The decode kernel the plugin already ran for other models fit Muse-Glimmer with its
  own norm, gate and NoPE layers handled outside or by its options.
- Retest a refuted idea after the bottleneck moves. The transformer model type showed nothing behind the gather and
  5% after it.
- Size the KV pool to the workload. A pool sized to "all free memory" made every decode step pay for memory it never
  used.
- Keep a change only if the answers hold: greedy repeats, known answers and a benchmark, on the same node and client
  as the baseline.

## Get started: configurations and launch commands

**Hardware and software** (trn3, the head-to-head rows; the trn2 rows used the text-only builds listed in
[results/sglang-text-trn2](../results/sglang-text-trn2/README.md))

| | vLLM | SGLang |
| --- | --- | --- |
| Instance | trn3, 4 devices (claim `l-lnc2`, LNC2, 16 logical cores), TP=16 | same node |
| Image | `public.ecr.aws/neuron/pytorch-inference-vllm-neuronx:0.32.0.1.3.0-neuronx-py314-sdk2.34.0-ubuntu26.04` | `public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04` |
| Neuron SDK | 2.34 (neuronx-cc 2.29) | 2.33 (neuronx-cc 2.28.7631, torch-neuronx 2.14.3) |
| Framework | vLLM 0.32, vllm-neuron fork `muse-tkg-attn` (fa94e71: the decode attention kernel and its K/V write) | SGLang 43881a7, sglang-neuron fork `muse-glimmer-vision` (6bbd0ef; the sweep ran at fb5c50b; PR sgl-project/sglang-neuron#46) |
| Kubernetes job | [`muse-glimmer-30b-vllm-trn3-bench-job.yaml`](../muse-glimmer-30b-vllm-trn3-bench-job.yaml) | [`muse-glimmer-30b-sglang-trn3-bench-job.yaml`](../muse-glimmer-30b-sglang-trn3-bench-job.yaml) |

Both jobs run [`scripts/trn3_sweep.sh`](../scripts/trn3_sweep.sh): one server per user count, then every client below.

**vLLM** (one user; for C users: `--max-num-seqs C`, `"num_seqs_buckets": [C]`, `--num-gpu-blocks-override` 256C+256)

```bash
git clone -b muse-tkg-attn https://github.com/yahavb/vllm-neuron && git -C vllm-neuron checkout fa94e71
pip install -e vllm-neuron/contrib/models/muse_glimmer

export VLLM_NEURON_BACKEND=neuron_native NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--model-type=transformer \
  MUSE_GLIMMER_TKG_ATTN=1 MUSE_GLIMMER_TKG_KV_WRITE=1 MUSE_GLIMMER_KV_ONEHOT_GATHER=1
vllm serve meta-models/Muse-Glimmer-30B --served-model-name Muse-Glimmer-30B \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 16 --max-model-len 2048 \
  --max-num-seqs 1 --max-num-batched-tokens 1024 --num-gpu-blocks-override 512 --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 1, "video": 1}' --media-io-kwargs '{"video": {"num_frames": -1}}' \
  --reasoning-parser muse_glimmer --default-chat-template-kwargs '{"reasoning_strength": "low"}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024], "num_seqs_buckets": [1]},
    "encoder_neuron_config": {"encoder_attention_block_size": 1024,
    "num_encoder_input_buckets": [1024, 1564, 1632, 2080], "encoder_cache_num_blocks": 16}}'
```

**SGLang** (one user; for C users: `--max-running-requests C --cuda-graph-bs-decode 1 C/2 C`, and
`--max-total-tokens 32768` at 32; one server for 1 to 32 users: `--max-running-requests 32 --cuda-graph-bs-decode 1 2 4
8 16 32 --max-total-tokens 32768`. The fb5c50b sweep ran `MUSE_GLIMMER_PREFILL_BUCKETS=128,512` without
`MUSE_GLIMMER_PREFILL_FRESH`)

```bash
git clone -b muse-glimmer-vision https://github.com/yahavb/sglang-neuron && git -C sglang-neuron checkout 6bbd0ef
pip uninstall -y sglang-neuron && pip install --no-deps --no-build-isolation -e sglang-neuron

export SGLANG_PLATFORM=neuron NEURON_LOGICAL_NC_CONFIG=2 SGLANG_NEURON_DECODE_CONTEXTS=256,512 \
  MUSE_GLIMMER_TKG_ATTN=1 MUSE_GLIMMER_NEURON_MODEL_TYPE=transformer MUSE_GLIMMER_IMAGE_SHAPES=644x476 \
  MUSE_GLIMMER_VISION_TP=1 MUSE_GLIMMER_PREFILL_BUCKETS=128,256,384,512,640,768,896 MUSE_GLIMMER_PREFILL_FRESH=2 \
  MUSE_GLIMMER_LM_HEAD_IN_OUT=1 \
  MUSE_GLIMMER_TKG_FUSED_NORM=1 MUSE_GLIMMER_TKG_SB_OUT=1 MUSE_GLIMMER_MLP_SPLIT=1 MUSE_GLIMMER_NORM_ADD=1 \
  MUSE_GLIMMER_NORM_ATTN=1 MUSE_GLIMMER_TKG_HEADSPLIT=1 MUSE_GLIMMER_HS_OPROJ=1 MUSE_GLIMMER_MLP_KERN=1
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-30B --served-model-name Muse-Glimmer-30B \
  --host 127.0.0.1 --port 30000 --tp-size 16 --context-length 2048 --chunked-prefill-size 1024 \
  --max-running-requests 1 --cuda-graph-bs-decode 1 --max-total-tokens 16384 --mem-fraction-static 0.6 \
  --disable-radix-cache --reasoning-parser muse --default-chat-template-kwargs '{"reasoning_strength": "low"}'
```

**Benchmarks** (the same commands against either port, 8000 or 30000)

```bash
python3 scripts/sglang_text_client.py --url http://127.0.0.1:30000 --model Muse-Glimmer-30B --max-tokens 256 --runs 4
python3 scripts/gsm8k_openai.py --url http://127.0.0.1:30000 --model Muse-Glimmer-30B --num-questions 100
python3 scripts/muse_bench.py --url http://127.0.0.1:30000 --check --vcost        # answers, vision time
python3 scripts/muse_bench.py --url http://127.0.0.1:30000 --bench --no-warm --modes image,video \
  --concurrency 8 --waves 4 --min-requests 4                                      # image and clip under load
python3 -m sglang.bench_serving --backend sglang --port 30000 --dataset-name random-ids --random-input-len 512 \
  --random-output-len 256 --random-range-ratio 1 --num-prompts 32 --max-concurrency 8   # text under load (SGLang)
vllm bench serve --base-url http://127.0.0.1:8000 --model Muse-Glimmer-30B --dataset-name random \
  --random-input-len 512 --random-output-len 256 --ignore-eos --num-prompts 32 --max-concurrency 8   # (vLLM)
python3 scripts/pope_subset.py --url http://127.0.0.1:30000 --tsv POPE.tsv --n-pos 100 --n-neg 100 --nproc 1
```

**Profiling** (SGLang)

```bash
# system trace of any window
curl -X POST http://127.0.0.1:30000/start_profile -H 'Content-Type: application/json' \
  -d '{"activities": ["NEURON"], "output_dir": "/tmp/profile"}'
# ... one request ...
curl -X POST http://127.0.0.1:30000/stop_profile
# device profile of decode steps on rank 0, set at launch. Use a separate server launch for this one:
# a server started with these variables refuses /start_profile (HTTP 500).
export SGLANG_NEURON_PROFILE_SERVE_RANKS=0 SGLANG_NEURON_PROFILE_SERVE_START=16 SGLANG_NEURON_PROFILE_SERVE_STEPS=4
neuron-explorer view -n <decode.neff> -s <profile.ntff> --output-format summary-json
# instruction table (per engine, source line, DMA queue) for the breakdowns above
neuron-explorer view -n <decode.neff> -s <profile.ntff> --output-format parquet --output-file pq --ignore-event-trace
# timeline for ui.perfetto.dev (opens locally in the browser)
neuron-explorer view -n <decode.neff> -s <profile.ntff> --output-format perfetto
```

