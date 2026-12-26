# Video input and Muse-Glimmer vision in the sglang-neuron plugin

Base: fork branch `vision` (PR 41, Qwen3-VL-30B-A3B text plus image). Push to the fork (`yahavb/sglang-neuron`).
Branches: `video` (part 1, into PR 41), `muse-glimmer-vision` (parts 2 and 3, a new PR).

## Loop statement

/loop Add video input to the sglang-neuron plugin, then add image and video input to Muse-Glimmer-30B, and make the plugin's Muse-Glimmer beat vLLM and reach its theoretical ceiling. Work autonomously and never ask for permission. Hardware: trn3 first (trn3-dev1, including cordoned nodes, but first check why each node was cordoned and skip any with hardware faults); if no trn3 is free, use trn2 on the KEEP-ray cluster only (--context keep-ray). Never delete or stop other people's jobs. Base: fork branch `vision` (PR 41, Qwen3-VL-30B-A3B text and image). Part 1, video for Qwen/Qwen3-VL-30B-A3B-Instruct: accept video_url (mp4) through SGLang's chat API, use one fixed bucket of 12 frames at 352 px wide (what lbw-web sends: 0.75 s at 16 fps), add temporal M-RoPE positions, and run the vision tower as its own graph. Text and image requests must keep working. Gate: answer matches eager for a fixed clip and prompt. Part 2, Muse-Glimmer (meta-models/Muse-Glimmer-30B): start from the fork's muse-glimmer branches (text only). Add the vision tower from ~/Muse-Glimmer-30B (fullgraph, static shapes) as its own graph, add an embedding prefill, accept one JPEG image or the same 12-frame mp4, and drop --language-model-only. Gate: answer matches eager for a fixed image, a fixed clip and a fixed prompt. Part 3, performance: on the same hardware, prompts and inputs, benchmark the plugin and the vLLM Muse-Glimmer (deploy/trn2/muse-glimmer-30b-vllm.yaml); measure both yourself and do not rely on old numbers. Metrics: vision time, first-token time for an image and a clip, and tok/s at 1, 6 and 13 concurrent requests. Break each step into measured operations, compute each one's ceiling (memory bandwidth for decode, compute for prefill and vision), explain the gap, fix it, re-measure, and repeat until the plugin beats vLLM on every metric and each op is at its ceiling or has a measured reason it can't be. Watch every running pod and check each artifact as soon as it appears. Record each result, refuted ideas included, in docs/MUSE_GLIMMER_LOOP.md. Commit to fork branches `video` and `muse-glimmer-vision`. Every meaningful contribution goes into a PR: video work, once its gate passes, is added to PR 41 (sgl-project/sglang-neuron, head fork branch `vision`; merge onto the latest fork/vision, never force-push, since other sessions push there too) with its measured results in the PR description; Muse-Glimmer image and video work goes into a new PR against sgl-project/sglang-neuron main with its gate and vLLM comparison numbers; later wins are pushed to the same PR they belong to. When the plugin wins, deploy it on the cluster the demo uses, point lbw-web's VLM_URL at it, and confirm that /api/describe returns a correct answer. Report in a few lines, in plain words.

## Hardware (2026-12-24)

trn3-dev1 cluster, trn3 nodes:
- 192-22, 192-59, 192-9: schedulable, no workload pods.
- 192-72: cordoned by the consolidator, reason "empty" (no fault): usable.
- 192-6: cordoned, no reason recorded: check health before use.
- 192-95: tainted `grpo/bad-node`: skip.

## Results

(each measurement, refuted ideas included, goes here)

## Ceilings (first estimate, trn3, TP16 on 4 devices)

- Decode reads the decoder weights once a step. 52 layers x 484M (attention 85M incl. the gate, MLP 399M) + LM head
  1.35B = 26.5B params = 53 GB in bf16. At 4.9 TB/s per chip x 4 = 19.6 TB/s: 2.7 ms a step, about 370 tok/s at 1
  stream. Measured before (text only): 118.8 tok/s, a third of it.
- Fixed collective cost: two all-reduces a layer at about 14 us each = 1.5 ms a step. Weights plus collectives:
  about 4.2 ms, about 240 tok/s, unless the all-reduces overlap or fuse.
- Vision tower: 50 layers, hidden 1536, about 1.85B params, so about 3.7 GFLOP a patch. A 644x476 image has 1564
  patches (5.8 TFLOP); the 8-frame 480x368 clip has 2080 (7.7 TFLOP). vLLM runs the tower whole on every rank. Split
  over 16 ranks, it should take a few ms. The chip FLOP rate still has to be confirmed from the spec sheet and a
  matmul microbenchmark.

## Part 3: vLLM baseline

vLLM measured 2026-12-25 on trn3 node 192-72, TP16 on 4 devices (claim `l-lnc2`, LNC2). Image: DLC
0.32.0.1.3.0 (SDK 2.34). vllm-neuron fork branch `muse-tkg-attn` at fa94e71: main 7d5031c plus the decode
attention kernel and its in-kernel K/V write. Flags MUSE_GLIMMER_TKG_ATTN=1, TKG_KV_WRITE=1, KV_ONEHOT_GATHER=1.
Max model length 2048, prefill chunk 1024, prefix caching off, encoder buckets [1024, 1564, 1632, 2080]. Vision
is on. This is the setting behind the blog's trn3 vLLM rows.

The job is `mg-vllm-bench`, from `muse-glimmer-30b-vllm-bench-job.yaml` on Muse-Glimmer-30B branch `mg-bench`
(commit 001e7bf). The client is `scripts/muse_bench.py` on the same branch. The inputs are in `bench_inputs/`:
- lake_352x208.jpg, from lingbot example 03.
- cat_12f_16fps_352x208.mp4: 12 frames at 16 fps.

Each request matches /api/describe: 256 tokens with ignore_eos. Cold requests are each unique (a text nonce and a
2x2 marker pixel block in the media). Warm requests repeat one identical request. The full log is at
/tmp/mg-vllm-bench.log.

The job ran two servers in turn: one built for 1 sequence, then one built for 13 (sequence buckets [6, 13],
3584 KV blocks, 48 encoder cache blocks). Each server passed the answer check before timing:
- image: "A solitary tree stands in a lake before mountains under blue sky." (432 prompt tokens)
- clip: "White cat wearing tortoise sunglasses by the ocean." (592 prompt tokens)

1-sequence server, 1 request at a time:
- Text: first token 0.076 s; decode 111.7 tok/s.
- Image cold: first token 0.385 s; server prefill 0.367 s. Image warm: 0.080 s (the encoder output is reused).
- Clip cold: first token 0.561 s; server prefill 0.506 s. Clip warm: 0.102 s.
- Decode is 111.6-111.7 tok/s with or without media.
- Vision cost (first token with media minus text-only at the same prompt length): image 0.312 s (438 tokens),
  clip 0.480 s (598 tokens). The text-only first token is 0.077 s at about 440-600 tokens.
- vLLM's log has no encoder timing line. The server prefill time from /metrics includes the vision tower.

13-sequence server (cold requests; first token median / p90, decode per stream median, total):
- 1 request at a time: decode 69.7-69.9 tok/s for every input. One request is padded to the 6-sequence graph,
  so the 1-sequence numbers above are the C=1 baseline.
- Text: C=6 0.305 / 0.495 s, 66.3 tok/s, 370 tok/s total. C=13 0.584 / 0.972 s, 53.9 tok/s, 626 total.
- Image: C=6 1.338 / 2.257 s, 56.2 tok/s, 261 total. C=13 2.651 / 4.484 s, 39.7 tok/s, 367 total.
- Clip: C=6 1.853 / 3.104 s, 52.5 tok/s, 228 total. C=13 3.643 / 6.151 s, 35.4 tok/s, 307 total.
- Warm repeats at C=13: image 0.749 s, 612 total; clip 0.825 s, 606 total. Text-like, because the vision tower
  runs once.
- Server mean prefill at C=13 cold: image 0.688 s, clip 0.934 s. Mean queue time: image 1.59 s, clip 2.16 s.
  Each cold media prefill (tower plus prefill) stalls decode for every running stream. That is why per-stream
  decode drops to 35-40 tok/s with media at C=13, against 54 with text.

Phase wall times: clone and install 6 s; weights from node cache 41 s; 1-sequence server compile and load 331 s
(empty NEFF cache); check 7 s; vision cost and C=1 bench 137 s; 13-sequence server compile and load 260 s; check
7 s; bench 275 s. End to end 1066 s.

## Part 2: Muse-Glimmer image and video

Branch `muse-glimmer-vision` (fork): fork/vision plus the 8 Muse text commits of `muse-glimmer-30b-text` (the 0.2.0
release snapshot under them not taken). Hardware: trn3 node 192-9, TP16 on 4 devices (`l-lnc2`), one held pod
(`mg-muse-dev`), CPU-only pod (`mg-muse-ref`) for the HF eager reference. Inputs: `bench_inputs/lake_352x208.jpg` and
`bench_inputs/cat_12f_16fps_352x208.mp4` from Muse-Glimmer-30B branch mg-bench (001e7bf), the same as the vLLM run.

- Not ported: SGLANG_NEURON_MULTI_REQ_PREFILL and SGLANG_NEURON_FRESH_PREFILL_TABLE exist only on `muse-glimmer-pr`;
  they conflict with this branch's own packed prefill (SGLANG_NEURON_PREFILL_PACK), and the runtime refuses unknown
  SGLANG_NEURON_* variables. SGLANG_NEURON_MUSE_GLIMMER_TKG_ATTN is accepted (same as MUSE_GLIMMER_TKG_ATTN).
- SGLang's own Muse-Glimmer processor class takes images only and writes no image start/end tokens; the plugin uses
  the transformers MuseGlimmerProcessor (as vLLM), with the vLLM port's fixed shapes and 8-frame pick.
- Eager reference (HF bf16, CPU, same prompt ids and pixels as the server's dump): image 432 prompt tokens, answer
  "Single tree in lake with mountains under blue cloudy sky." (366 s on CPU); clip 592 tokens, "White cat wearing
  tortoise sunglasses by the ocean."
- Gate, plugin 80df0e5 (vision tower whole on every rank, 644x476 + video graphs, TKG decode): image reply
  token-identical to eager (100 tokens); clip: same final answer, the reasoning differs at one phrase ("at beach
  water" vs "by water", token ~20); repeats identical. Prompt ids identical to eager for both. Text: SGLang's text path
  sends 41 prompt tokens (one more BOS than the template renders), so the text gate scores against eager on 41.
- Vision tower, whole on one rank: image 184-218 ms, clip 288-312 ms (upload + graph, synced). Compile 67-78 s a
  graph.
- C=1 (1-sequence server, 80df0e5, MM dump on): first token text 0.126 s, image 0.519 s, clip 0.676 s (vLLM 0.076 /
  0.385 / 0.561); decode 62-68 tok/s a stream (vLLM 111.7). The decode is far below the 118.8 tok/s measured on the
  text branch: checked next with a text-only server of this branch.
- Gate, scored token by token: the eager model was fed the server's answer and asked for its own top choice at each
  step. Image: 99 of 99 tokens agree. Clip: 72 of 73; the one miss ("at" for "by") is a near tie, 0.062 apart in
  log-probability. Text: the server's prompt has a second BOS (41 tokens), so eager was rerun on those 41 tokens.
  Its final answer is the server's word for word ("Still water mirrors snow-capped peaks under silent, pale morning
  light."); 105 of 107 tokens agree, and both misses are exact ties (gap 0.0) inside the reasoning. Gate passes.
- Text-only server of this branch (--language-model-only, same flags): decode 117.5 tok/s at 1 stream, first token
  0.097 s. So the branch base is fine; the drop to 62-68 tok/s comes from the media server. Cause found in the
  media runtime: it remapped token ids past the vocabulary to 0 with an eager torch.where on every step, decode
  included, a device round trip each step (about 7 ms). Fixed: remap in prefill only.
- Vision tower split over the 16 ranks (MUSE_GLIMMER_VISION_TP=1: one head a rank, the MLP split by columns and
  rows, two all-reduces a layer): image 38-40 ms, clip 46 ms, against 184-218 / 288-312 ms whole on one rank.
  Each graph compiles in 47 s. Gate: the image and the clip answers now match eager token for token (the clip's
  earlier near tie went eager's way). Commit dc37425.
- Found by the gate's repeats: serve.sh left SGLang's prefix cache on, so a repeated image reused 384 cached
  prompt tokens and prefilled only 48. That gave a different, still correct answer ("A solitary tree stands in a
  lake before mountains under blue sky.", vLLM's answer word for word). It also made the earlier warm first-token
  times too good. vLLM runs with prefix caching off, so all later runs use --disable-radix-cache.
- 1-sequence server, vLLM's flow (check, vision cost, C=1), plugin dc37425, tower split, prefix cache off, reasoning
  parser on. Results in /cache/mg-muse/bench_s1.json. The check passes for all three: text "Still water mirrors
  snow-capped peaks under silent, pale morning light.", image "Single tree in lake with mountains under blue cloudy
  sky.", clip "White cat wearing tortoise sunglasses by the ocean."
  - Vision cost: image 0.062 s, clip 0.105 s. vLLM: 0.312 / 0.480 s.
  - First token, cold: text 0.099 s, image 0.161 s, clip 0.204 s. vLLM: 0.076 / 0.385 / 0.561 s.
  - Decode at 1 stream: text 117.5 tok/s, image 112.9, clip 112.6. vLLM: 111.7 for all three.
  - Text first token still loses by 23 ms. Only the 1024-token prefill graph is built, so a 46-token prompt runs
    padded to 1024. Next: add smaller prefill graphs.
- 13-sequence server, vLLM's flow (check, then C=1, 6, 13). Plugin dc37425 plus opt-in small prefill graphs
  (MUSE_GLIMMER_PREFILL_BUCKETS=128,512), decode graphs for 1, 6 and 13, KV pool 32768 tokens. Results in
  /cache/mg-muse/bench_s13.json. The check passes, with answers close to eager but not token for token: text "...
  under silent, pale blue sky.", image "Single tree standing in lake before mountains under blue cloudy sky.", clip
  unchanged. The smaller prefill graphs change the bf16 sums.
  - Per stream / total tok/s at 6: text 62.8 / 367, image 59.4 / 319, clip 59.1 / 298. vLLM: 66.3 / 370,
    56.2 / 261, 52.5 / 228.
  - At 13: text 58.0 / 723, image 52.3 / 568, clip 50.1 / 502. vLLM: 53.9 / 626, 39.7 / 367, 35.4 / 307.
  - First token at 13 (median, cold): image 0.97 s, clip 1.53 s. vLLM: 2.65 / 3.64 s.
  - First token at 1: text 0.053 s (the 128 graph; vLLM 0.076), image 0.198 s, clip 0.290 s.
  - Loses: text at 6 streams (62.8 against 66.3). Decode at 1 stream fell to 70.6 tok/s on this server, against
    117.5 on the 1-sequence server. The suspect is the KV pool, twice as large here (32768 against 16384 tokens).
    Rerun next with 16384, which still holds 13 x 856 tokens.
- KV pool size confirmed as the cause: a 1-sequence server with a 32768-token pool decodes 72.4 tok/s, against
  117.5 at 16384. So the decode step pays about 5.4 ms per 16384 pool tokens, even with the kernel's in-place K/V
  write. At 16384 that is most of the 8.5 ms step, a lead for the decode ceiling (likely the graph copying the
  caches it mutates). The 13-sequence server reruns with a 16384 pool.

## Part 1: Qwen3-VL video

Plugin branch `video` (fork, on `vision` bc168ca): 71d5497 (video input), 5f8d774 (tower-row dump for the CPU check),
96fff89 (docs/VIDEO.md). Gate and jobs: qwen3-vl branch `mg-video`. Flag QWEN3_VL_VIDEO=1. Details are in
docs/VIDEO.md on the branch.

- The Neuron image has neither torchcodec nor decord, so SGLang cannot decode a video at all. The plugin decodes the
  mp4 with PyAV, keeps all 12 frames (SGLang's default 2 fps would keep 4), and refuses any other shape with a 400.
- The HF processor resizes the clip to 352x192. That gives grid 6 x 12 x 22: 396 tokens in 6 runs of 66, with
  timestamp tokens between the runs. SGLang's M-RoPE positions are used as they come.
- The tower runs as a second graph. In the sequence-parallel tower each temporal group is its own attention segment,
  through a mask. Both tower graphs emit 396 rows, so one prefill graph serves text, image and video.
- Inputs match the CPU reference: same RGB frames, same fp32 patches (both sha256-checked), and 481 prompt tokens on
  both sides.
- Tower against HF on the same patches, relative RMS error of the merged output against fp32:
  - server: 3.8%;
  - HF bf16, the rounding scale: 2.6%;
  - HF with no group mask: 53%.
- Gate: the server's greedy answer is identical on every cold run and across 4 servers. Teacher-forced through the
  CPU model:
  - fp32: 125 of 128 top-1, cross-entropy 0.322. The other three tokens are near-ties, with gaps of 0.63, 0.06 and
    0.04 logits.
  - bf16: 123 of 128, cross-entropy 0.324.
  - The CPU bf16 greedy answer first differs at word 12, at a 0.75 logit gap.
- Paired runs on node 192-72 (video off, then video on, same cache, 8 requests a stream, 256 tokens):
  - Video: first token 110 ms at 1 stream. Decode 281.6 / 152.6 / 123.8 tok/s a stream at 1 / 6 / 13 streams;
    totals 748 and 1276 tok/s at 6 and 13. Tower median 12.9 ms (image tower 11.75 ms).
  - Image, off then on: first token 88 vs 90 ms. Decode 291.4 vs 308.5 / 142.1 vs 142.5 / 114.5 vs 114.4 tok/s at
    1 / 6 / 13 streams.
  - Text, off then on: 73 vs 71 ms first token, 280 vs 309 tok/s.
  - No regression. The 1-stream decode varies by about 6% between runs either way.
- Refuted: the first video-on run on node 192-9. Every number was about 3x slower, text too, because the node's CPUs
  were 93% busy (my own CPU reference plus another agent's jobs). Benchmark only on a quiet node.
- Open:
  - A repeat of the same clip flips a near-tie at word 36, and its first token is no faster than a cold one. The
    prefix cache may not hit whole; the cause is not found.
  - The tensor-parallel tower path for video has not run on hardware.
  - Every plugin file counts toward the compile cache stamp, so any code change needs a new CACHE_TAG.
- 13-sequence server with a 16384-token pool (plugin 3b2320e, same flags otherwise). Results in
  /cache/mg-muse/bench_s13p16k.json. The check passes, with the same answers as the 32768-pool run. The plugin now
  beats vLLM on every metric:
  - 1 stream: text first token 0.035 s, decode 117.9 tok/s. Image 0.116 s, 113.7 tok/s. Clip 0.195 s,
    112.6 tok/s.
  - 6 streams, per stream / total tok/s: text 86.0 / 503, image 81.2 / 439, clip 77.8 / 397. vLLM: 66.3 / 370,
    56.2 / 261, 52.5 / 228.
  - 13 streams: text 72.5 / 904, image 65.2 / 713, clip 60.1 / 617. vLLM: 53.9 / 626, 39.7 / 367, 35.4 / 307.
  - First token at 13 streams (median, cold): image 0.75 s, clip 1.14 s. vLLM: 2.65 / 3.64 s.
- PR from fork muse-glimmer-vision to sgl-project main: blocked by the auto-mode permission check; not opened.

## Part 3: decode toward the ceiling

trn3 node 192-9 (CPUs idle before every timing), TP16 on 4 devices, one held pod `mg-muse-dev`. One stream, text,
256 or 200 tokens. Device times come from neuron-explorer captures of rank 0 of the decode graph (context 256, all
16 ranks running). Plugin 3b2320e, then 00f6c52.

KV pool size:
- Not the cause. With a 32768-token pool, one stream decodes 117.5 tok/s, the same as with 16384. The decode graph
  takes 8.48 ms on the device with the 32768 pool and 8.61 ms with the 16384 pool. The graph reads no pool-sized
  data: the kernel writes its one slot in place, and the warm-up proves the caches are not copied back.
- The earlier 72.4 tok/s did not come back on a rerun. One idea refuted: a graph compiled fresh in the same process
  runs slow. A new 1024-context decode graph, compiled at launch, ran at 109 tok/s, which is right for its longer
  context. Not found. The likely cause is other CPU work on the node at that time. The recipe line is corrected.

Ceiling numbers:
- HBM: the busiest 10 us of the decode moves 515-537 GB/s per physical core. That is 4.1-4.3 TB/s for the chip's 8
  physical cores. The spec says 4.9 TB/s a chip. The profiler's bandwidth figure implies 1.18 TB/s per logical core,
  so 4.7 TB/s a chip.
- Weights a rank: 1.573 G decoder parameters plus 84 M of LM head, 3.31 GB in bf16. Floor: 2.8 ms a step, about
  356 tok/s.
- Collectives: 105 all-reduces a step (the embedding, then two a layer), 13 KB each. Median 10.0 us, fastest
  7.7 us, 1.10 ms in all. Weights keep streaming during them (183 GB/s a physical core inside their windows, 207
  over the step), so most of that time is hidden. Weights plus all-reduces, done one after the other: 3.9 ms,
  256 tok/s.
- The profiler reports the cores' activity throttle capping use at 50% for 94% of every capture, standalone kernels
  included. It is a hardware power limit, not a software setting.

Where the 8.6 ms step goes (before the fixes):
- Each layer takes about 151 us, against a floor of about 65 us (its 65 MB at 1.18 TB/s plus two all-reduces).
- Input norm before the attention kernel: about 11 us.
- Attention kernel (nkilib attention_block_tkg): about 57 us. Its own weights are only 6.8 MB, about 6 us at floor.
  The kernel waits about 13 us for them, because a kernel loads its weights only once it starts, so nothing is
  prefetched. Then about 24 us goes to the serial attention chain for a 256-token context (mask, RoPE, softmax,
  K/V write).
- Attention all-reduce: about 12 us.
- The two norms between attention and the MLP: about 11 us.
- MLP matmuls: about 50 us for 50 MB, about 1 TB/s per logical core, which is 85% of peak.
- MLP all-reduce: about 9 us.
- Step tail: 487 us. Of that, the LM head took 368 us, because F.linear on the [V/tp, H] shard made the compiler
  transpose the whole shard on the PE every step (86% of the step's PE FLOPs). Sampling took about 100 us.
- Device time and wall time agree within about 0.1 ms, so host gaps are not a factor.

Fixes, each gated against HF bf16 eager run token by token on the server's replies:
- MUSE_GLIMMER_LM_HEAD_IN_OUT=1 stores the LM head shard as [H, V/tp]. The LM head drops from 368 to 182 us (floor
  143), the tail from 487 to 291 us, and the device step from 8.61 to 8.27 ms. Decode goes from 117.4 to
  119.3 tok/s. Gate: image 108 of 109 tokens agree (one miss with a 0.25 gap, "A" for "Single", which gives vLLM's
  answer); clip 71 of 72 (gap 0.125); text 105 of 107 (two exact ties). Commit 00f6c52.
- MUSE_GLIMMER_TKG_FUSED_NORM=1 moves the layer's input RMSNorm into the attention kernel (gamma is 1 + w in fp32),
  and the output gate's normed input is computed beside it. Decode goes from 119.3 to 120.6 tok/s. Gate: clip 72 of
  72; image 98 of 100 (gaps 0.44 and 0.25), answer "Single tree standing in lake before mountains under blue cloudy
  sky."; text 105 of 106 (one exact tie). Commit 05fb3e4.
- Net: one stream goes from 117.4 to 120.6 tok/s (vLLM 111.7). 6 and 13 streams were not rerun with the two flags.

Next, the biggest gap left: the attention kernel, about 45 us a layer over its floor, 2.3 ms a step. Its weight load
cannot be prefetched, and its chain is serial. Two ways in: do the QKV projection outside the kernel, so the
compiler can prefetch it during the MLP, or fuse a whole layer into one kernel. After that come the norms between
attention and the MLP (about 11 us a layer) and the 105 all-reduces (1.1 ms, mostly hidden).

Refuted:
- Weight DMA issued by GpSimd (software descriptor generation) as the limit. --internal-disable-dge-levels=io puts
  the weights on static DMA: GpSimd falls from 38.6% to 10.6% busy, but the device step goes from 8.27 to 8.45 ms,
  and serving falls to 79-92 tok/s, unsteady, because the runtime now patches descriptors on each call.
- The generic compiler model type in place of transformer: 117.0-117.4 tok/s, no change.
- nkilib's MLP decode kernel at this shard (H 6656, I 1248 a rank): 81.7 us standalone for the layer's 50 MB,
  against about 50 us for the graph's own matmuls. Not used.

## Part 3: attention and multi-stream

Plugin 05fb3e4 unless noted; flags MUSE_GLIMMER_TKG_ATTN=1, LM_HEAD_IN_OUT=1, TKG_FUSED_NORM=1. trn3 TP16 on 4 devices.

Hardware:
- The power throttle is on every node, not only 192-9. The same decode graph (rank 0 of 16, context 256), captured on
  192-9 and on 192-59: the throttle caps the cores at 50% for 95% of the capture on both, and the device step is
  8.35 ms on 192-9 and 8.28 ms on 192-59. neuron-monitor reports no power or throttle readings on this SDK (the only
  source is the profiler). It is a hardware limit and part of the ceiling.
- 192-72 could not be used: the cluster's consolidator cordoned it ("freeing") the minute a pod landed there and moved
  the pod to 192-9; then it freed 192-9 the same way and moved the pod to 192-59. The dev pod now carries the
  annotation consolidate.trn/allowed: "false" (the consolidator's opt-out) and stays on 192-9, which is now otherwise
  empty.

6 and 13 streams with both flags (13-sequence server, --cuda-graph-bs-decode 1 6 13, 16384 tokens, radix cache off,
decode contexts 256 and 512, prefill buckets 128 and 512; cold requests, 256 tokens; per stream median / total;
vLLM from Part 3: vLLM baseline in brackets):
- Text: 1 stream 122.3 (111.7). 6 streams 84.4 / 494 (66.3 / 370). 13 streams 70.8 / 883 (53.9 / 626).
- Image: 1 stream 118.8. 6 streams 82.7 / 445 (56.2 / 261). 13 streams 63.2 / 693 (39.7 / 367). First token at 13:
  0.767 s (2.651 s).
- Clip: 1 stream 117.4. 6 streams 79.2 / 403 (52.5 / 228). 13 streams 58.8 / 607 (35.4 / 307). First token at 13:
  1.138 s (3.643 s).
- Answer check passed. Against the same server without the two flags (plugin dc37425, Part 3: decode toward the
  ceiling), 1 stream gains 4% (117.9 to 122.3 on this server), while 6 and 13 streams lose 1-3% (text 13 streams
  72.5 / 904 before). Every number still beats vLLM.

Attention kernel, looked at instruction by instruction (rank 0, layer 20, context 256):
- Per layer, the weight DMAs run near 500 GB/s per physical core only about 60 of the 150 us. They stop in two
  windows: inside the attention kernel (about 25 us) and from the attention all-reduce to the first MLP matmul (about
  30 us). The weights the compiler prefetches during attention (about 11 MB a physical core) are all it holds; the
  rest of the MLP waits for the serial chain.
- The kernel's last DMA, the attention output store, took 11.5 us for 1 KB. With two query heads a rank, nkilib
  stores [d_head, B * heads] from SBUF into [B, heads, d_head, 1] in HBM one 4-byte element per descriptor (its
  contiguous store only covers one head a rank). The other core sat in a core barrier waiting for it.

Kept: MUSE_GLIMMER_TKG_SB_OUT=1 (commit 4b4ee95). The kernel keeps its output in SBUF; a wrapper kernel transposes it
on the PE and stores [B * heads, d_head] as whole rows. Device step 8.27 -> 7.76 ms (MLP segment 79.5 -> 70.1 us: its
weight DMAs no longer queue behind the slow store). One stream 120.6 -> 128.3 tok/s. Gate (teacher-forced against HF
bf16 eager): image 99 of 99, answer "Single tree in lake with mountains under blue cloudy sky."; clip 71 of 72 (one
miss, gap 0.125, "water" for "ocean"; the answer still says ocean); text 105 of 106 (gap 0.062).

13-sequence server with SB_OUT as well (same settings as above; per stream / total; vLLM in brackets):
- Text: 1 stream 128.8 (111.7). 6 streams 92.2 / 538 (66.3 / 370). 13 streams 76.5 / 951 (53.9 / 626).
- Image: 1 stream 127.5. 6 streams 87.3 / 468 (56.2 / 261). 13 streams 66.8 / 727 (39.7 / 367); first token at 13
  0.755 s (2.651 s).
- Clip: 1 stream 126.7. 6 streams 83.2 / 420 (52.5 / 228). 13 streams 61.5 / 632 (35.4 / 307); first token at 13
  1.119 s (3.643 s).

Refuted:
- QKV projection outside the kernel (a plain matmul the compiler can prefetch, the kernel fed the projected row with
  an identity W_qkv): 118.8 tok/s against 120.6; device step 8.45 ms against 8.27; attention segment 73.1 against
  71.9 us. The kernel's own weight load was not on the critical path once the output store is counted; the extra HBM
  round trip of the projected row costs more. Not kept.
- The norms between attention and the MLP: the compiler lays the [1, 6656] row on 26 partitions, and each norm's
  cross-partition sum goes through a DMA (about 2 us of the norm's 4 us; four norms a layer are on the serial chain,
  9 us from the first to the MLP's first matmul). Taking the mean square as a matmul with a ones column, so the PE
  sums over the partitions: 127.7 tok/s against 128.3. Not kept.

Where a layer's 143 us goes now (one stream, context 256): attention kernel about 25 us, gate and o_proj about 10 us,
attention all-reduce 9 us, norms about 11 us, MLP about 59 us (its 50 MB a rank near the DMA rate), MLP all-reduce
9 us. The weight DMAs are idle about 50 us of each layer, during the serial chain from the kernel to the first MLP
matmul. The ceiling stays 2.8 ms of weights a step (3.9 ms with the all-reduces one after the other); the step is
7.76 ms. Closing more of it needs the next layer's weights in flight during that chain, which the compiler's
prefetch (about 11 MB a physical core) does not do, or a whole layer in one kernel that streams weights itself.

## trn2 deployment

2026-12-25, KEEP-ray, trn2 node 120-137 (the only trn2 node without kimi). Both servers TP8 on 2 devices at LNC2
(claim `m-trn2`), prefix caching off, same client (`scripts/muse_bench.py`, mg-bench 14402a9), same inputs.
- Plugin: fork `muse-glimmer-vision` 05fb3e4, no code change needed on trn2 (the vision tower splits 2 heads a
  rank at TP8). Flags of PR 46. One server: 13 running requests, decode graphs 1, 6, 13, KV pool 16384, image
  sglang-neuron v0.1.0 SDK 2.33. Deployment `muse-glimmer-30b-sglang` + ClusterIP Service (lingbot-world-v2
  779b7d8, deploy/trn2/muse-glimmer-30b-sglang.yaml). First start 29 min (download, compile); restart with the
  node cache about 10 min (warm-up 331 s).
- vLLM: job `mg-vllm-bench-trn2` (the trn3 bench job at TP8), DLC 0.32.0.1.3.0, vllm-neuron `muse-tkg-attn`
  fa94e71. One server built for 1 sequence (C=1, vision cost), then one for 13 (C=1, 6, 13). Log
  /tmp/mgt2/vllm-bench-trn2.log; plugin log /tmp/mgt2/bench_plugin.log. The vLLM run overlapped the plugin's
  compile on the same node (CPU load); its decode was steady (min = median).
- Check passes on both. Plugin: image "A solitary tree stands in a lake before mountains under blue sky.", clip
  "White cat wearing tortoise sunglasses by the ocean." vLLM: image "Single tree standing in lake before mountains
  under blue cloudy sky.", same clip answer.
- Vision cost: plugin image 0.075 s, clip 0.127 s; vLLM 0.382 / 0.573 s.
- C=1, cold first token (plugin / vLLM 1-sequence server): text 0.091 / 0.133 s, image 0.152 / 0.510 s, clip
  0.272 / 0.703 s. Decode a stream: text 71.0 / 65.7, image 70.1 / 65.7, clip 69.9 / 65.7 tok/s. vLLM's
  13-sequence server decodes 45.1 at C=1.
- C=6, cold (first token median; decode a stream; total tok/s): text 0.285 s, 56.2, 319 vs 0.500 s, 42.5, 236;
  image 0.463 s, 53.2, 292 vs 1.769 s, 37.0, 177; clip 0.810 s, 50.3, 261 vs 2.357 s, 35.1, 159.
- C=13, cold: text 0.553 s, 46.0, 546 vs 0.966 s, 33.9, 392; image 0.950 s, 42.3, 477 vs 3.503 s, 26.4, 253; clip
  1.570 s, 38.4, 405 vs 4.640 s, 24.0, 218.
- The plugin wins every cold metric. One loss, warm repeats at C=1 (the same clip again): clip first token 0.199 s
  against vLLM's 0.158 s (41 ms). The warm image is 0.100 against 0.139 s. At C=6 and 13 the plugin also wins warm.
- Demo: lbw-web VLM_URL is the plugin's Service. /api/describe during a live lake session: "Serene lake reflecting
  blue sky, clouds, mountains, forested shores." in 2.1 s (called inside the cluster); dragon scene: "First-person
  view riding a dragon over misty mountains." Through kubectl port-forward the same call took 18-25 s: the tunnel
  is shared with the frame stream; the plugin itself answered in 1.5-2.5 s. lbw-dit 18.6 fps steady, first frame
  0.50 s; the first session after the DiT start ran 15.9 fps over its first quarter.
- Found on the way: the plugin pod's readiness probe (1 s timeout) failed under 13-stream load, because /health
  runs a 1-token generation; probes now 10 s.

## Part 3: weight streaming through the layer

Plugin 4b4ee95, then 8b3d52e. Flags TKG_ATTN, LM_HEAD_IN_OUT, TKG_FUSED_NORM, TKG_SB_OUT. trn3 node 192-9, TP16 on 4
devices. Cheap loop: the decode graph's StableHLO (TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS=1) compiled offline
with neuronx-cc (70 s) and captured on rank 0 (50 s); the offline NEFF of 4b4ee95 reproduces the server's 7.76 ms.

What the profile shows (rank 0, layer 20, one stream, context 256):
- The weights do not wait. By 32 us into a layer the next MLP (25 MB a physical core) is already in SBUF; the DMAs
  then stop for lack of SBUF space, not for lack of issue. The layer is a serial chain, not a weight stream.
- The MLP's matmuls hold the weights stationary (128x128 tiles); the PE can take a tile every 33 ns, about 1 TB/s a
  physical core, faster than HBM.
- The chain's waits: gate_up was split by the compiler with gate on one physical core and up on the other, so
  silu(gate) * up waited about 11 us for a core-to-core copy of 2,320 four-byte elements, queued behind weight DMAs
  on the same 16 DMA engines. Each matmul result store before an all-reduce waits 3-4 us behind weight DMAs the same
  way. Every graph norm sends its partial sums between the two physical cores (two handshakes a norm).
- GpSimd issues every weight DMA (software descriptors, about 0.7 us each whatever the size): 72 a layer, 52 us of
  GpSimd a layer, in order with the all-reduce triggers.

Kept:
- MUSE_GLIMMER_MLP_SPLIT=1 (commit 8b3d52e): gate and up as two matmuls on the fused weight's two column halves; each
  core then holds the gate and up columns it multiplies. Device step 7.76 -> 7.51 ms. Gate (teacher-forced against HF
  bf16 eager): clip 71 of 72 (gap 0.125, "water" for "ocean"), image 99 of 100 (one exact tie), text 105 of 106 (gap
  0.062); answers unchanged. 13-sequence server, per stream / total (before in brackets): text 1 stream 132.6 (128.8),
  6 streams 97.4 / 567 (92.2 / 538), 13 streams 84.7 / 1048 (76.5 / 951); image 129.0, 92.0 / 498 (87.3 / 468),
  74.9 / 831 (66.8 / 727); clip 127.8, 87.7 / 446 (83.2 / 420), 68.2 / 699 (61.5 / 632).

Refuted (device step of the offline NEFF; 7.76 ms base, 7.51 ms with MLP_SPLIT):
- Backend options that move or reorder DMAs, none outside noise (7.75-7.83 ms): --enable-dma-prefetch,
  --cc-dma-alignment-mode=0, --enable-hwdge-trigger-engine-scheduling, --enable-postsched-hwdge-trigger-engine-selection
  (alone and with DGE trigger modeling), --global-dma-ordering-optimization=1, --postsched-dma-lookahead with
  --enable-postsched-dma-reorder, --dma-qos-for-prefetch=P3 / P0 (and tp-collective P0), --disable-auto-dma-qos-labeling,
  --enable-dma-bw-sharing (with and without QoS). -O2 is already the decode's level. On top of MLP_SPLIT:
  --min_split_size 40960, --vn_limit 40960, --enable-dma-desc-reuse (7.50-7.53 ms); the weight DMAs keep their size.
- The down projection as a batch of two over the intermediate halves (so each core would use only its own half of
  silu(gate) * up): 127.3 tok/s against 131.9, device step 7.80 ms. The compiler still copies between the cores, and
  the down matmul stays paced by one PSUM-to-SBUF copy per 128 outputs.

Kept, one-row graphs only:
- MUSE_GLIMMER_NORM_ADD=1 (commit aa1da93): after each all-reduce, one NKI kernel on physical core 0 takes the norm
  of the reduced row, adds the residual and norms the sum for the next projection (the row as [128, 52] a partition,
  the sums over partitions by a ones matmul). The chain from the attention all-reduce to the first MLP matmul goes
  from 10.0 to 8.8 us. Device step 7.51 -> 7.41 ms. Gate: the same three misses as MLP_SPLIT (gaps 0.125, 0.0,
  0.062), answers unchanged. 13-sequence server with it on every graph: 1 stream text 135.2, image 134.1, clip 133.6
  (132.6, 129.0, 127.8 without); 13 streams text 87.3 / 1078 (84.7 / 1048), image 74.4 / 824 (74.9 / 831), clip
  67.2 / 688 (68.2 / 699); but 6 streams lost 4-7% (text 93.9 / 548 against 97.4 / 567, rerun the same; image
  85.4 / 465 against 92.0 / 498; clip 80.6 / 415 against 87.7 / 446). So the flag applies to one-row graphs; the 6- and
  13-row graphs are the MLP_SPLIT ones measured above.

Where a layer's ~135 us goes now (one stream): attention kernel about 38 us, gate and o_proj 5-13 us after it, the
store and trigger before each all-reduce 4-6 us (behind weight DMAs on the same engines, and behind GpSimd's weight
descriptor work), two all-reduces about 10 us each, the norm kernel about 9 us, gate/up 20 us and down 10 us of PE,
the core-to-core copy of silu(gate) * up for the down matmul about 5 us. Weights are not the limit: the DMAs idle
about 60 us a layer because SBUF already holds the next MLP. Next: the attention kernel's serial chain, the per
all-reduce handoff (about 12 us a layer, 0.6 ms a step), and the 6-row graph's loss with the norm kernel.

## Part 3: all-reduce hand-off and attention chain

Number of record at aa1da93, all shipped flags, 13-sequence server (contexts 256/512/2048), every NEFF compiled fresh,
node load 39 of 192 CPUs. Per stream / total tok/s: text 135.1 at 1 stream, 97.3 / 567 at 6, 84.7 / 1048 at 13;
image 134.1, 92.1 / 498, 74.9 / 829 (first token at 13 streams 0.61 s); clip 133.7, 87.7 / 445, 68.2 / 699 (first
token 1.02 s). Against vLLM (6 streams 66.3 / 56.2 / 52.5, 13 streams 53.9 / 39.7 / 35.4 per stream) this is 1.47-1.67x
at 6 streams and 1.57-1.93x at 13. Answers correct (tree in water, white cat in sunglasses, the lake text). The gate
must run on a one-row server without the reasoning parser: with it the served text drops the " to=self<|message|>"
prefix and the teacher-forced compare misaligns.

Where the hand-off time goes (profile of the one-row step, 7.41 ms, layer 20 134.5 us): the weight prefetch fires
2.5-3 MB of software-DGE DMAs on all 16 engines right after each all-reduce, and every small latency-critical move
waits about 3 us behind them: the reload of the all-reduce output, the next kernel's input load, and the o_proj store
on the Scalar queue (that one also waits 1.3 us behind an activation-table load for silu). The (1 + w) norm scales
were being recomputed on device every step (a matmul, a copy and 13 KB of stores).

Kept, all opt-in and gated (misses near ties, answers unchanged):
- fp32 norm scales precomputed at load, rsqrt on GpSimd (no table reload), and the attention kernel taking the
  already-normed row under NORM_ADD. One stream: text 134.4, image 130.2, clip 130.2 on a one-row server (134.8 text
  before): neutral. Gate: clip 71/72 (gap 0.125), image 99/100 (exact tie), text 105/106 (gap 0.062).
- MUSE_GLIMMER_NORM_ATTN: the norm-add after each MLP and the next layer's attention in one kernel (one-row graphs).
  One stream: text 135.3, image 131.4, clip 131.4 (+0.7-0.9%). Offline step 7.407 ms, within the 0.1 ms noise. Its
  input load still waits 2.8 us behind the weight DMAs. Gate: clip 71/72 (0.125), image 108/109 (0.25), text 105/106
  (0.062). On the 13-sequence server: text 136.0, 98.7 / 574, 84.7 / 1048; image 132.5, 90.8 / 491, 74.9 / 831;
  clip 131.3, 85.7 / 438, 68.3 / 699. Neutral against the record (text +1%, image and clip -1 to -2% at 1 and 6). Commit e713613.

Refuted:
- DMA priority classes (4 classes with the spill reload first and the prefetch last; cc DMA priority after
  scheduling; collective DMAs first): 7.37-7.46 ms against 7.38-7.48. The reload started 0.8 us earlier but stayed
  behind the weights. Spill reloads on software DGE: 7.63 ms, worse.
- Sigmoid and silu written through exp (one activation table): neutral (text 134.9), gate slightly looser.
- Platform attention patches (I-column QKV tiling, QKV/O weights on hardware DGE, no core split): text 130.3, image
  and clip 128.0, about 4% worse. Norm and QKV whole on each core (with hardware DGE, no split): text and image
  answers wrong, since the kernel's input is sharded over the two cores.
- NORM_ADD at 6 rows not retried: its per-partition DMAs (128 x B descriptors of 104 B) and one-core work cost more
  than they save, so it stays on one-row graphs.

## Part 3: prefetch ordering and attention kernel chain

Plugin e713613, then 7d7e9a4. Flags as the record (TKG_ATTN, LM_HEAD_IN_OUT, TKG_FUSED_NORM, TKG_SB_OUT, MLP_SPLIT,
NORM_ADD, NORM_ATTN). trn3 node 192-9, TP16 on 4 devices, dev pod recreated from the same spec. One-row screens: one
stream text, image and clip on a one-row server (context 256), gate on the same server. Offline numbers: the decode
StableHLO compiled with neuronx-cc and captured on rank 0; "segment sum" is the step minus its head and tail, steadier
than the span.

What the NORM_ATTN profile shows (rank 0, layer 20, 133.1 us):
- The all-reduce output reload (13 KB, 272 packets of 49 B on 16 engines) is issued 0.4 us after the all-reduce ends
  but its first packet starts at 3.2 us: the weight prefetch (3.3 MB on the same 16 engines, issued 1.7 us before the
  all-reduce ended) runs from -2 to 5.6 us. The prefetch is not fired by the all-reduce: the DMAs stream from the MLP
  through the all-reduce into the next layer, as SBUF frees.
- GpSimd is the shared, in-order resource. It issues every weight DMA (0.7-1 us each) and also runs the kernel's
  cross-core waits, mask iota, affine select and the K/V write. A prefetch DMA that waits for an SBUF buffer to free
  blocks the GpSimd queue: core 1's mask iota waited 21.6 -> 28.0 us behind one, so core 1 ran ~4.5 us behind core 0,
  and core 0's softmax exchange (GPSIMD SB-to-SB sendrecv) then waited 5.8 us for it.
- Weight DMAs idle about 50 us a layer (4-12, 34-36, 44-48, 52-76 and 78-92 us); the next MLP is in SBUF by ~34 us.

Kept: MUSE_GLIMMER_TKG_HEADSPLIT=1 (commit 7d7e9a4). The two cores split the attention kernel by query head (2 query
heads, 1 KV head a rank): each runs attention_block_tkg as a one-core program on its head with its own [H, 3 d] QKV
columns (two load-time parameters a layer), attention over the whole prior, both writing the same K / V; under
NORM_ATTN each core does the whole norm-add. No QKV partial-sum exchange and no softmax exchanges between the cores.
- One-row screen: text 136.9, image 135.3, clip 135.3 (NORM_ATTN alone 135.3, 131.4, 131.4). Gate: clip 71/72 (gap
  0.125, "water" for "ocean"), image 108/109 (gap 0.25, "A" for "Single"), text 104/107 (gaps 0.062, 0.188, 0.062);
  answers "Single tree ..." / "White cat wearing tortoise sunglasses by ocean." / "Still water mirrors snow-capped
  peaks under silent, pale blue sky."
- Offline: span 7.407 -> 7.263 ms, segment sum 6.892 -> 6.745 ms; layer 20 133.1 -> 125.9 us; the attention
  all-reduce is triggered at 47.6 us into the layer instead of 56.5.
- 13-sequence server (contexts 256 and 512, cold, per stream / total; record in brackets): text 137.4 (135.1),
  102.1 / 594 (97.3 / 567), 86.8 / 1073 (84.7 / 1048); image 136.0 (134.1), 93.4 / 505 (92.1 / 498), 75.6 / 836
  (74.9 / 829); clip 135.2 (133.7), 87.7 / 447 (87.7 / 445), 68.7 / 703 (68.2 / 699). Answer check passes. Faster at
  1 stream (+1.1-1.7%), no loss at 6 and 13 (text +4.9% at 6).

Refuted:
- --enable-parallel-queues (offline, on the head-split graph): segment sum 6.769 against 6.745 ms.
- Fused norm (MUSE_GLIMMER_NORM_FAST, not kept): the norm-add kernels' norms as 5 instructions instead of 7 (square
  and sum in one scalar_tensor_tensor with a reduce, mean by a 1/H ones matmul, x * rstd * gamma in one). The Vector
  engine has no power op (the compile rejects op pow), so the rsqrt stays on GpSimd. With head-split: text 135.6,
  image and clip 134.7, against 136.9 / 135.3. Not faster.
- The in-kernel K/V write as the cause of the wait between the attention output and o_proj (~15 us in the head-split
  profile; the write is the kernel's last GpSimd work). Ceiling test with the write removed (answers wrong): text
  136.6, image and clip 136.2, the same as with it. The wait is the cores' end-of-kernel barrier and GpSimd's queue,
  not the write; moving the write to the graph was not built.
- The platform's opt-in attention patches on top of head-split (one-row screen, one stream, text / image / clip;
  head-split alone 136.9 / 135.3 / 135.3): QWEN3_VL_MOE_ATTN_HWDGE=1 134.5 / 131.7 / 131.7 (worse);
  SMALL_ACT=1 137.4 / 135.7 / 135.7 (+0.3%, noise); PE_KT=1 136.9 / 135.3 / 135.3 (no change); QKV_ICOL=1 133.3 / 134.7 / 134.7 (worse).

Kept (recipe only, a platform flag): head-split plus QWEN3_VL_MOE_ATTN_IOTA_EARLY=1. One-row: text 137.8, image and
clip 137.3; gate the same as head-split alone (clip 71/72, image 108/109, text 104/107, same near ties). 13-sequence
server, cold (head-split alone in brackets): text 137.9 (137.4), 102.0 / 593 (102.1 / 594), 86.4 / 1066 (86.8 / 1073);
image 137.3 (136.0), 93.5 / 505 (93.4 / 505), 75.8 / 839 (75.6 / 836); clip 137.3 (135.2), 88.0 / 448 (87.7 / 447),
68.9 / 704 (68.7 / 703). Answer check passes. Small: +0.4% text, +1.0% image, +1.6% clip at one stream; text at 13
streams -0.4% (within noise).
Not tried: BLKPRE / VIDX_PRE (Muse's decode attention does not use the paged block tables), QKROW (no q/k norm),
RSQRT_POOL (the input norm is in Muse's own norm-add kernel).

## Part 3: o_proj gap and end-of-kernel barrier

Plugin 22efa71 (= 4dc1825 code) plus the change below. Flags as the record (TKG_ATTN, LM_HEAD_IN_OUT, TKG_FUSED_NORM,
TKG_SB_OUT, MLP_SPLIT, NORM_ADD, NORM_ATTN, TKG_HEADSPLIT). TP16 on 4 devices.

Hardware (2026-12-25): 192-9 was cordoned by the consolidator ("empty", after the old dev pod left), 192-72 by the
consolidator ("freeing"), 192-6 with no reason (healthy conditions, others' jobs ran there for two days). Within
minutes another user's jobs took all 16 devices of 192-9, 192-22 and 192-59. 192-72 then hung (the pod's health check
finished but its container never exited, exec into it hung, the node went NotReady minutes later), so I left it. The
dev pod runs on 192-6 (its matmul health check passed), later with a CPU request of 48 (limit 64) instead of 22.
Caches, gate references and inputs were copied from 192-9's disk; the model was downloaded again (49 s). Four
generator pods of another user share 192-6. When the node's 1-minute load is above ~110 (mostly their disk waits;
about 95 of 192 cores busy), one-stream decode drops to ~80 tok/s, with an occasional full-speed sample. Runs at
that load were thrown out, and the bench now waits for the load to fall below 80 before it starts. Offline
device-time captures do not depend on it.

Baseline on this node (head-split, one-row screen, quiet node): text 137.9, image and clip 136.2 tok/s; rerun 137.8 /
136.1 / 136.1. Offline device step 7.206 ms (the ledger's 7.263 on 192-9).

Kept: MUSE_GLIMMER_HS_OPROJ=1 (with TKG_HEADSPLIT and NORM_ADD; one-row decode graphs). Each core applies its own
query head's output gate and o_proj inside the head-split kernel, right after its attention. The gate is x @ G_s,
52 matmuls with the weights stationary, giving [d, 1] like the attention output, then rounded to bf16 and passed
through a bf16 sigmoid, as HF eager does. Then gated * attn and o_proj over every column: 52 matmuls whose output
puts column p * 52 + j at partition p, column j (the norm-add kernels' row layout). The two cores add their fp32
partials in the kernel: each sends the other, over GpSimd's SBUF-to-SBUF sendrecv, the half of the columns the other
stores (26 elements a partition), adds the half it gets, and stores its half of the rank's [1, H] row. The graph
all-reduces that row. G_s and O_s are load-time parameters ([2, H, d] and [2, d, 52, 128] a layer; o_proj rows
pre-permuted so each j is one contiguous [d, 128] tile).
- Offline (rank 0, one stream, context 256): device step 7.206 -> 6.432 ms; segment sum 6.688 -> 5.917 ms. Layer 20:
  the attention all-reduce triggers at 36.0 us into the layer instead of 46.3 us, and the graph's gate, sigmoid,
  o_proj and store after the kernel are gone.
- One-row screen: text 153.8, image and clip 147.5 tok/s (base 137.9 / 136.2 / 136.2). Gate (teacher-forced against
  HF bf16 eager): clip 71/72 (gap 0.125, "water" for "ocean"); text 104/106 (two exact ties); image 98/100 (" before"
  for " with", an exact tie, and " water" for " lake" at a gap of 0.75). Answers: "Single tree in water before
  mountains under blue cloudy sky." / "White cat wearing tortoise sunglasses by ocean." / "Still water mirrors
  snow-capped peaks under silent blue sky."
- The shipped code (commit 2c50e5d on muse-glimmer-vision; the exchange always on, the refuted options below removed)
  measures the same: one-row screen text 153.5, image and clip 147.5; gate identical (clip 71/72, image 98/100, text
  104/106, the same positions); offline span 6.490 ms, segment sum 5.974 ms. The 13-sequence run below is that code.
  Recipe on muse-glimmer-vision-docs-backup 4d28f32.
- The 0.75 miss is not this change. Given the same forced prefix ('... Probably: "Single tree in'), the head-split
  baseline server also continues " water before mountains". Its free run never gets there because it picks "A" one
  token earlier (the record's gap-0.25 miss).
- 13-sequence server (contexts 256 and 512, reasoning parser, cold, per stream / total; record in brackets): text 154.9
  (137.4), 103.0 / 597 (102.1 / 594), 87.3 / 1078 (86.8 / 1073); image 149.2 (136.0), 94.1 / 507 (93.4 / 505),
  75.9 / 838 (75.6 / 836); clip 147.6 (135.2), 88.5 / 447 (87.7 / 447), 68.9 / 702 (68.7 / 703). Answer check
  passes. One stream +12.7% text, +9.7% image, +9.2% clip. 6 and 13 streams are level (their 6- and 13-row graphs
  keep the graph's o_proj). Warm at 13 streams: image 80.6 / 929, clip 74.2 / 792.

Steps on the way, and refuted:
- The two partials as rows of a [2, H] output, all-reduced as two rows and added by the norm-add kernel: device step
  7.071 ms, one stream text 140.9, image and clip 139.7. Gate clip 71/72 (0.125), image 108/109 (0.25), text 104/106
  (exact ties). The attention all-reduce grew from 8.4 to 14.4 us a layer (26 KB instead of 13 KB), which ate about
  6 of the ~14 us gained. Replaced by the in-kernel sum.
- The first build kept the gate and its sigmoid in fp32: text 139.7, image and clip 138.8 (two-row version). The bf16
  rounding matches eager and was no slower (140.9 / 139.7).
- The cores' exchange on the DMA rings instead of GpSimd's SBUF-to-SBUF DMA (dma_engine dma): segment sum 6.19 ms
  against 5.92, span 8.47 ms. Worse.
- Sigmoid through the softmax's exp table (1 / (1 + exp(-g)), no table switch): text 153.6, image and clip 147.4,
  the same as the sigmoid (153.8 / 147.5). The table load is no longer on the chain. Not kept.
- Not tried: pinning the activation table (no NKI control found; the sigmoid's table load at ~21 us into the layer
  overlaps the attention now), moving the GpSimd op to another engine (the exchange stays on GpSimd: the DMA-ring
  variant was worse).

Where a layer goes now (layer 20, 118 us; offline step 6.43 ms against the ~3.9 ms floor): from the MLP all-reduce to
the attention all-reduce trigger 36 us (norm-add, QKV, attention, gate, o_proj, the cores' exchange), attention
all-reduce 13 us, MLP 52 us, MLP all-reduce 15 us. Next, the MLP segment (52 us for ~25 MB a physical core) and the two
all-reduces (~28 us a layer, partly skew between ranks).

## Part 3: attention section and all-reduces

Plugin 2c50e5d plus the changes below. Flags as the record (TKG_ATTN, LM_HEAD_IN_OUT, TKG_FUSED_NORM, TKG_SB_OUT,
MLP_SPLIT, NORM_ADD, NORM_ATTN, TKG_HEADSPLIT, HS_OPROJ). TP16 on 4 devices.

Hardware (2026-12-25 evening): another user's trainer pods hold all 16 devices of 192-9, 192-22, 192-59 and 192-72
(two pods of 16 device slots each); 192-95 keeps its bad-node taint. 192-6 has 4 generator pods of another user on
devices 4-11, so the dev pod (same spec as before: owner label, consolidator opt-out, l-lnc2 claim, CPU request 48)
went there again; its matmul health check passed on all 16 logical cores. The node's 1-minute load swung between 40
and 270 (their pods), so compiles took up to twice as long; the bench still waits for a load below 80.

Ceilings per segment (offline profile of the shipped 2c50e5d graph, rank 0, layer 20, 118.1 us; HBM rate measured
in the busy bins, about 470-500 GB/s a physical core):
- MLP: 25 MB of weights a physical core (gate and up 16.6 MB, down 8.3 MB). If streamed during the MLP, 50-53 us;
  but the weights are prefetched, so the bound is the PE: 520 gate/up tiles and 260 down tiles at one 128 x 128 tile
  per 33 ns, about 26 us, plus the norm-add (~4 us) and the cross-core sum (~2 us): about 32 us. Measured from the
  attention all-reduce's end to the MLP all-reduce's trigger: 54.9 us (norm-add kernel on one core 8 us, gate/up and
  down 35 us, then 11.6 us from the last down matmul to the trigger).
- The 11.6 us after the MLP: the compiler splits the down projection over the two cores by its contraction, so each
  core holds an fp32 partial of the [1, H] row; core 1's partial goes to HBM and core 0 reloads it (27 KB, the
  spill-reload queue), and two of the 16 engines' reload packets waited 3 us behind weight DMAs. Then the cast, the
  store (behind weights again) and the trigger.
- Attention section (MLP all-reduce end to attention all-reduce trigger): 37 us. Its weights are 8.5 MB a physical
  core (17 us at the DMA rate) and are already in SBUF when it starts (loaded about 40-70 us earlier).
- All-reduce: 13 KB over 16 ranks. Rank skew is not the cause: captures of ranks 0, 5 and 12 (same NEFF) differ by
  0.4-0.5 us median in end - trigger, spread 1.6 us. The cause is the weight DMAs running at the same time on the
  same 16 engines: end - trigger against the weight-queue bytes moved during it correlates at 0.80 (2c50e5d) and 0.94
  (with the MLP kernel below); with no weight traffic it is 7.8-10 us, with 7 MB 16.6 us. A weight packet is small
  (median 2.5 KB, 81 ns), so this is bandwidth sharing with the collective's ~70 small packets an all-reduce, not one
  long descriptor in the way.

Offline metric: the per-layer sum (the 51 spans from one MLP all-reduce's end to the next, rank 0), which a recapture
of the same NEFF reproduces within 0.01 ms (the span and the old "segment sum" move with the capture's start barrier,
up to 5 ms once). Shipped 2c50e5d: 6.114 ms (attention section 34.5 us, attention all-reduce 15.0, MLP 53.6, MLP
all-reduce 12.9, medians a layer).

Kept: MUSE_GLIMMER_MLP_KERN=1 (one-row decode graphs, with NORM_ADD and MLP_SPLIT). The norm-add after the attention
all-reduce and the whole MLP in one NKI kernel. Each physical core does the whole norm-add, then gate and up over its
own 624 of the rank's 1248 intermediate columns (weights stationary, 128 x 128 tiles, in their graph layout: chunk j of
the contraction is rows p * 52 + j, contiguous a partition), silu(gate) * up rounded as the graph rounds, and the down
projection over its own 624 rows into 52 output tiles; the two cores then add their fp32 partials (each sends the other
the 26 tiles the other stores, GpSimd SBUF-to-SBUF), and a PE transpose makes each tile one 256 B row for the store.
No new parameters. CPU simulation (nki.simulate) against numpy: residual exact, MLP row max error one bf16 step
(relative L2 2e-5).
- First build (4 load groups): per-layer sum 6.114 -> 6.016 ms; MLP 53.6 -> 49.2 us a layer, the attention all-reduce
  15.0 -> 10.2 us (no weight traffic during it any more), but the MLP all-reduce 12.9 -> 16.6 us (the next layer's
  gate and up weights now load during it). One-row screen: text 156.3, image 154.3, clip 154.3 tok/s (shipped
  153.5 / 147.5 / 147.5). Gate: clip 71/72 (gap 0.125, "water" for "ocean"), image 98/100 (the known 0.75 " water"
  and an exact tie), text 104/106 (two exact ties); answers right.
- Load groups: 13 groups of 4 chunks: 5.895 ms (the all-reduces 14.0 / 12.6 us); 26 groups: 6.056 ms (attention
  all-reduce 20.3 us). Kept 13.
- The norm-add kernels' loads reordered (norm scales and residual before the all-reduced row): alone 6.016 -> 5.997;
  with 13 groups 5.895 -> 5.857 ms. Kept under the same flag. The all-reduced row's load still issues after the
  all-reduce and its 128 packets of 104 B wait ~2.5 us behind the weight DMAs.
- Where the MLP kernel's 49 us go (layer 20): norm-add 4 us, gate and up 24 us (8 us at the full PE rate, then 4 us at
  half rate, repeating: the activity throttle), silu 2 us, down 9 us, partial sum and store 2 us, then 3.3 us until
  the store's packets get onto the engines (behind the next layer's weight loads) and 1.6 us to the trigger.

Refuted (per-layer sums; the MLP kernel with 4 groups is 6.016 ms):
- DMA QoS on the kernel's weight loads (priority 3) with its output store at priority 0: 5.947 (span) / no change in
  the all-reduces (16.6 us). The engines do not reorder by it here.
- The kernel's weight loads on hardware DGE from the Sync engine (off GpSimd's in-order queue): 6.38 ms span,
  attention sections 76 us. Much worse.
- The kernel's core exchange on the DMA rings (dma_engine dma) to free GpSimd's queue: 6.53 ms span, worse.
- Runtime collective settings on the capture of the 13-group NEFF (5.892 ms): NEURON_RT_DBG_CC_DMA_QOS_SERVICE_LEVEL
  0 / 3 (5.890 / 5.865), NEURON_RT_DBG_MESH_CC 1 / 0 (5.890 / 5.889), NEURON_RT_DBG_KANGARING_CC=1 (5.890),
  NEURON_RT_DBG_CC_DMA_PACKET_SIZE=65536 (5.894). No effect on the all-reduces.
- Shipped code (commit 7106328 on muse-glimmer-vision; 13 groups and the reordered loads under the one flag, refuted
  knobs removed): offline per-layer sum 5.864 ms (span 6.220 ms against 6.490). Gate on the one-row server identical:
  clip 71/72 (0.125), image 98/100 (0.75 and an exact tie), text 104/106 (two exact ties). Recipe on
  muse-glimmer-vision-docs-backup 1b53d37.
- 13-sequence server (contexts 256 and 512, reasoning parser, cold, per stream / total; record in brackets). The bench
  now waits for a node load below 80 before each point (bq.sh), since one ~10 min run no longer fits a quiet window;
  one run that did not wait read 101-160 tok/s at one stream. Text 159.9 (154.9), 103.0 / 598 (103.0 / 597),
  87.3 / 1078 (87.3 / 1078); image 154.5 (149.2), 95.2 / 520 (94.1 / 507), 75.9 / 834 (75.9 / 838); clip 153.6 (147.6),
  88.6 / 446 (88.5 / 447), 68.9 / 698 (68.9 / 702; a first clip 13 run that began as the load rose read 66.8 / 690 and
  was rerun). Answer check passes. One stream +3.2% text, +3.6% image, +4.1% clip; 6 and 13 streams level (the
  graphs of more rows keep the graph's MLP). Warm at 13 streams: image 80.6 / 935, clip 74.2 / 792.

Where the graphs of more rows go (offline captures of the 13-sequence server's NEFFs, context 256, rank 0):
- 13 rows: layer 200 us (step about 10.4 ms): attention section 95.5 us, attention all-reduce 16.7, MLP 70.3, MLP
  all-reduce 17.7. In the attention section and before the MLP, the graph's four norms and two adds take about 45 us a
  layer (bins dominated by the norms' copies and cross-core sums), the fused norm inside the attention kernel 6 us,
  the attention for 13 rows 24 us, the graph's gate and o_proj ~20 us.
- 6 rows: layer 173 us: attention section 72.5, all-reduces 15.2 / 17.4, MLP 66.8.

Graph norms of more rows in one kernel (MUSE_GLIMMER_NORM_ADD_ROWS, not shipped): the post-attention add and both
norms as one kernel on a [rows x 16 or 8, hidden / 16 or 8] layout (all 128 partitions busy; a block-diagonal ones
matmul for the per-row sums; each core stores half). Simulation exact at 6 rows, one-ulp at 13.
- First build (gammas loaded by 12 software-DGE DMAs on GpSimd), 13-sequence server: one stream unchanged (text
  160.1, image 154.5), text 90.3 / 526 at 6 and 84.7 / 1047 at 13 (record 103.0 / 598, 87.3 / 1078); image 85.5 / 471,
  75.2 / 829; clip 13 69.2 / 701. Offline 6-row layer median 199 us against 173: the gamma DMAs wait in GpSimd's
  queue behind the weight loads.
- Gammas on hardware DGE (Sync / Scalar, one DMA per row block): standalone 13-row kernel 29 us, most of it semaphore
  waits before its first DMA (~9 us); its compute is ~14 us. Server: text 94.9 / 552 at 6, 83.9 / 1038 at 13. Answer
  check passes. Still worse than the graph's own norms. Refuted; code not kept.
- Head-split attention computing the gate's sigmoid before the o_proj weight loads (MUSE_GLIMMER_HS_GATE_EARLY, not
  shipped), on top of the MLP kernel: per-layer sum 6.097 ms against 5.864 (MLP all-reduce 15.1 against 11.6 us,
  the moved loads collide with it). Refuted; code not kept.
- Merged head fb5c50b (Muse branch + fork/vision PR 41), record flags incl. MLP_KERN, one-row server: gate identical
  to 7106328 (clip 71/72 gap 0.125, image 98/100 gaps 0.75 and 0, text 104/106 two exact ties). Its one-stream bench
  ran at node load ~250 (another user's pods) and is not a speed reading.
- Same build, Qwen/Qwen3-VL-30B-A3B-Instruct with the video job's settings (QWEN3_VL_VIDEO=1, TP16, context 4096),
  cold compile 16 min: text, image and clip all answer correctly ("A lone tree stands in a calm lake...", "A white
  cat wearing sunglasses in the water.").

## Part 3: prefill first token at 512+ tokens

Ceilings, raw first token with the fresh flags (buckets 128..896 and MUSE_GLIMMER_PREFILL_FRESH=1), ms:

| op | measured | floor | gap | reason |
| --- | --- | --- | --- | --- |
| host, HTTP to first streamed token, excluding the device prefill | ~12 | ~12 | 0 | launch fences and submits, first decode submit; not attacked |
| device prefill, 512 tokens | ~44 | 16 (FLOPs at the measured PE rate; weights 2.7) | ~28 | slope ~78 us a token, 2.5x the PE ceiling; steps every 256 tokens; all-reduces ~5 |
| device prefill, 640 tokens | ~53 | 20 | ~33 | same; the fresh graph removed the 24-page KV gather and mask |
| 32 users, queueing | 2561 median | vLLM 1577 | ~1000 | one request a prefill forward; vLLM packs waiting prompts |


Plugin fb5c50b with the recipe flags (1b53d37), one-row server (decode graph 1, 16384-token pool, chunk 1024, context
2048, radix cache off, reasoning parser on), trn3 node 192-6, TP16 on 4 devices, pod mg-muse-pf. The blog's vLLM pod
had finished; the blog's POPE pod ran on other devices of the node during the first runs, and other users' generator
pods kept the node's 1-minute load at 150-280 (runs wait for a load below 80 before each step).

Why "512 tokens" was slow (from the blog's server logs): sglang.bench_serving's random-ids prompts reach the server as
text and re-tokenize to 522-544 tokens, so each ran padded in the 1024 graph, like the 602-token text prompt. At several
users each waiting prompt is its own prefill forward (one request a forward, padded to 1024), run back to back: 8 users
queue 8 prefills of ~100 ms. vLLM runs a 1024-token budget a step with chunked prefill, so it packs about two of its
512-token prompts (and the running decodes) into one forward.

First token by operation (probe: /generate with exact input_ids, streamed, greedy, 5 a length; rank 0's host trace).
Baseline, ms, medians:

| op | 128 graph (128 tok) | 512 graph (442 / 512 tok) | 1024 graph (513 / 602 / 1024 tok) |
| --- | --- | --- | --- |
| client to scheduler receive (HTTP, no tokenizer) | 2.5 | 2.3-2.5 | 2.1-2.7 |
| scheduler select | 0.9 | 0.8 | 0.8-1.1 |
| prefill launch on the host (inputs 0.3, program-switch fences 1.3, submit 3.4) | 5.0 | 4.7-4.9 | 4.6-4.9 |
| prefill on the device (submit end to the next decode's submit, which waits on the prefill's outputs) | 23.5 | 44.2 | 84.5-84.8 |
| first decode's submit, before the first token is streamed | 3.4 | 3.2 | 3.0-3.3 |
| result, stream, detokenize, HTTP to the client | 1.1 | 1.0 | 1.1 |
| first token | 35.4 | 56.0 / 55.7 | 96.6 / 95.7 / 96.7 |

The chat path adds about 8 ms (template, tokenizer, reasoning parser): 442-token text 64 ms in the blog against 56 here.
So the device prefill holds the gap: 85 ms for the 1024 graph, and about 20 ms of it is there even at 128 tokens.

Ceilings (per rank, a logical core of two physical cores):
- PE rate, measured (bf16 matmul on one logical core, torch-neuronx, async): [4096 x 8192] @ [8192 x 8192] 85 TFLOP/s;
  the prefill MLP's gate/up shard [1024 x 6656] @ [6656 x 2496] 102 TFLOP/s, at 512 rows 87; the down shard
  [1024 x 1248] @ [1248 x 6656] 56. So about 100 TFLOP/s a rank, not the 160 the PE array's size gives (the activity
  throttle).
- FLOPs: the decoder's 25.2B parameters x 2 a token / 16 ranks = 3.15 GFLOP a token a rank (the LM head runs one row;
  the useful causal attention adds under 1%). At 100 TFLOP/s: 31.5 us a token, 16 ms for 512 tokens, 20 ms for 640, 32
  ms for 1024.
- Weight read: 3.3 GB a rank at ~1.2 TB/s, 2.7 ms, overlappable with the matmuls.
- Host floor: ~12 ms measured (HTTP 2.5, select 0.8, launch 4.7, the first decode's submit 3.2, stream 1.1), plus 8 ms on
  the chat path.

More prefill buckets (MUSE_GLIMMER_PREFILL_BUCKETS=128,256,384,512,640,768,896, default K/V gather), probe at exact
lengths, first token ms (baseline buckets 128,512 in brackets): 128 36.3 (35.4), 256 39.1, 384 55.1, 442 57.9 (56.0),
512 58.6 (55.7), 513 78.5 (96.6), 602 78.9 (95.7), 640 79.0, 768 78.1, 896 100.2, 1024 99.2 (96.7). The graphs come in
pairs: 128 ~ 256, 384 ~ 512, 640 ~ 768, 896 ~ 1024, about 20 ms a step of 256 tokens (78 us a token, 2.5x the FLOP
ceiling's 31.5). So a 640 bucket brings a 513-768-token prompt from 97 to 79 ms, still above vLLM's 78 ms at 602 text
(the chat path adds ~8 ms).

Refuted: MUSE_GLIMMER_KV_ONEHOT_GATHER=1 (vLLM's setting) for the prefill's prior read, same buckets: 128 41.4, 256
56.4, 384 64.2, 442 118.0, 512 116.9, 513 93.2, 602 93.0, 640 92.4, 768 95.6, 896 112.3, 1024 113.1 ms. Worse and
erratic (the 512 graph doubles). The K/V gather is not the prefill's fixed cost. (One run with
TORCH_NEURONX_PRESERVE_COMPILATION_ARTIFACTS on read 10-20 ms slower everywhere, decode steps 11 ms instead of 6.5; it
was rerun without.)

The prefill compiles at -O1 in neuronx-cc's modular flow (--modular-flow-mac-threshold=10, the platform's prefill
default); the decode at -O2 without it.

Refuted: the prefill at -O2 without the modular flow (new opt-in MUSE_GLIMMER_PREFILL_OPT=2), same buckets: 128 117.8,
256 39.2, 384 54.4, 442 56.8, 512 56.4, 513 78.4, 602 78.7, 640 78.2, 768 77.8, 896 99.1, 1024 98.2 ms. The same
staircase within 1-2 ms, the 128 graph three times slower, and each graph compiles in 2-6 min instead of 1.5. (An
offline capture of the 512 graph with zero inputs ran 0.85 s, 20x the served 44 ms, at both levels: zero block tables and
slot mappings are not a usable stand-in for this graph; profiles below are from the served graphs.)
- sglang.bench_serving random-ids 512 at one user with these buckets (prompts 522-539 tokens in the 640 graph): median
  first token 86.5 ms (node load 120-180), against 106.2 in the blog.

Served profile of the 128 graph (SGLANG_NEURON_PROFILE_SERVE_PHASE=prefill, rank 0): 21.3 ms on the device. 3.4 ms before
the first all-reduce (the embedding, and the prior K/V page gathers of several layers hoisted there: 1.9 ms of GpSimd
indirect DMAs), then 337 us a layer: attention segment 165 us (its all-reduce 39 us; Vector busy 54 us with the norms and
the fp32 softmax), MLP segment 172 us (all-reduce 43 us; its 50 MB of weights a rank come in on GpSimd's DMA queue,
~290 GB/s). 105 all-reduces of [128, 6656] take 5.1 ms. The PE is busy 7 ms. At 128 tokens the graph is bound by its
weight loads, all-reduce latency and per-layer elementwise work, not by FLOPs.

Kept (new, opt-in): MUSE_GLIMMER_PREFILL_FRESH=1. The prefill's attention reads the prior through the block table
(24 pages: the 2048 context plus the platform's 1024-token table pad) and masks every prior slot of a first chunk, so a
512-token chunk's scores were [2 heads, 512, 3584] in fp32, and every layer gathered 24 pages of K and V. With the flag
each bucket also has a graph for a first chunk (cached prefix 0: always with the radix cache off, for any prompt up to the
chunk), fed a one-page table: its attention spans one masked page plus the chunk. A later chunk keeps the whole-table
graph. Same keys, values and masks; the dropped columns were exact zeros after the softmax. Compile: two graphs a bucket
(16 at 1.5 min each). Probe with the 128-896 buckets (without the flag in brackets): 128 28.7 (36.3), 256 37.6 (39.1),
384 46.6 (55.1), 442 55.4 (57.9), 512 56.2 (58.6), 513 64.6 (78.5), 602 64.4 (78.9), 640 65.4 (79.0), 768 71.7 (78.1),
896 81.0 (100.2), 1024 90.8 (99.2) ms; decode steps unchanged (6.6 ms).
- One user (node load 110-180): sglang.bench_serving random-ids 512 median first token 73.7 ms (vLLM 89.6; blog SGLang
  106.2); the 602-token text prompt (muse_bench vision cost's text-only prompt) 72 ms (vLLM 78; blog 104), 442 tokens
  62 ms. Check passes (text, image, clip answers). Image first token 0.147 s, clip 0.226 s (blog 0.121 / 0.217 at a
  lower load: to be rechecked at a quiet node).
- Gate (one-row server, no reasoning parser, the 128-896 buckets with MUSE_GLIMMER_PREFILL_FRESH=1, HF eager teacher-forced
  score): clip 71/72 (" water" for " ocean", gap 0.125, as the record), image 108/109 ("A" for "Single", gap 0.25), text
  105/106 ("In" for "Need", gap 0.062). Only near ties: passes. (The record: clip 71/72, image 98/100 with a 0.75 gap,
  text 104/106.)
- Fewer graphs: under MUSE_GLIMMER_PREFILL_FRESH a later chunk (a cached prefix, only prompts over the 1024 chunk here)
  now runs the chunk's whole-table graph, so the buckets below the chunk have their first-chunk graph alone: 9 prefill
  graphs instead of 16 for the 128-896 buckets (each loads in about 1.5 min at startup).
- 2 users (server for 2 rows, decode graphs 1 and 2; bench_serving random-ids 512, 8 prompts, at most 2 in flight):
  median first token 92.2 ms, p90 122.1 (vLLM 138.0; blog SGLang 142.1); median TPOT 9.38 ms.
- 4 users (decode graphs 1, 2, 4; 16 prompts): median first token 168.5 ms, p90 226.1 (vLLM 221.1; blog SGLang 257.6);
  median TPOT 9.88 ms.
- 8 users (decode graphs 1, 4, 8; 32 prompts): median first token 257.4 ms, p90 408.9 (vLLM 395.1; blog SGLang 427.6);
  median TPOT 10.70 ms. Still one request a prefill forward: the win comes from each prefill being shorter (a 522-544
  token prompt runs the 640 first-chunk graph, ~50 ms on the device, instead of the 1024 graph's ~85).
- Code: fork muse-glimmer-vision 02ee916 (on fb5c50b).
- 16 users (decode graphs 1, 8, 16; pool 16384; 64 prompts): median first token 467.8 ms, p90 794.6 (vLLM 755; blog
  SGLang 769.8); median TPOT 13.48 ms (blog SGLang 14.40).

### One-user media and decode check, same pod back to back (fresh flags vs recipe flags)

Both pass the check. Warm first token, fresh flags then recipe: text 0.027 vs 0.035 s, image 0.078 vs 0.085 s,
clip 0.125 vs 0.153 s (cold: 0.027/0.037, 0.107/0.114, 0.163/0.199). Decode per stream identical: text 160.4,
image 154.7, clip 153.8 tok/s. Clip gains most because its 592-token prefill now runs the 640 fresh graph instead of
the 1024 chunk graph. The earlier 0.147 / 0.226 s image / clip readings were taken under load from other pods.

### 32 users (fresh flags, --max-running-requests 32, decode graphs 1 16 32, pool 32768)

bench_serving random 512, 128 prompts, 32 at a time: median first token 2561 ms (mean 2534, p90 4461), vLLM 1577 ms.
TPOT median 23.5 ms; output 953 tok/s. This is a loss. Reason: SGLang prefills one request per forward, so a wave of
32 arrivals waits 32 serial ~60 ms prefills (about 1.9 s for the last), and each prefill also stalls the 32-row decode.
vLLM packs waiting prompts into one prefill. The fix is packed prefill of fresh prompts (the existing
SGLANG_NEURON_PREFILL_PACK needs 512-multiple segments, and the media runtime refuses batch > 1); not done yet.

### Why 32 users read 2.56 s with the fresh flags and 1.509 s in the blog

Same server args in both (max-running 32, decode graphs 1 16 32, pool 32768, chunk 1024, parser on). The blog's exact
config (buckets 128,512, no fresh flag) rerun on my pod, host trace off, node load 60: median first token 1519 ms,
TPOT 18.5 ms, the blog's 1509 / 18.5 within noise. So the node is not the cause. In the 2.56 s run each ~530-token
prefill waited 133 ms on the device (host trace; median of 129), and they run back to back, so the wave takes 32 x 133
ms. TPOT rises too, because decodes pause for those prefills. The same fresh 640 graph waited 43-45 ms in the 2-, 4-,
8- and 16-user servers, whose pool was 16384 tokens. The blog's whole-table 1024 graph ran its prefills at 83 ms with
the 32768-token pool, its one-user speed. The fresh graphs are 3x slower only with the 32768-token pool.

Rerun of the fresh flags at 32 users with the host trace off: 2549 ms, so the trace was not the cause. One-user probe on that
32768-pool server: 128 tokens 52.9 ms, 512 82.3, 530 179.2, 640 189.1, 1024 116.4 (16384 pool: 28.7, 56.2, 64.6,
65.4, 90.8), decode 12 ms a token (6.6). Cause: the fresh graph's one-page KV gather (`k_cache[table]` with a [1, 1]
table); its cost grows with the pool. Fix: MUSE_GLIMMER_PREFILL_FRESH=2, where a first chunk reads no prior at all (the
packed path's block-diagonal attention over one request). On the 32768 pool: 512 51.0, 530 62.9, 640 63.4, 1024 88.4 ms;
decode 6.6 ms a token.

### Packing waiting text prefills (MUSE_GLIMMER_PACK_BUCKETS with SGLANG_NEURON_PREFILL_PACK=K)

Up to K waiting text first chunks share one forward, back to back in one row of the smallest pack graph that holds
them. Attention is block-diagonal causal (each token sees the earlier tokens of its own request), and no prior is read.
The scheduler admits a request only if it has no image or video and no cached prefix, and only while the pack's tokens
fit the largest pack graph. The platform's existing packing gives each request a whole 1024-token segment, so it would
run two ~530-token prompts as 2048 tokens.
Ceiling: device time per prefill ~8 ms + 69 us a token (fit of 128 and 1024). A single 530-token prompt runs the 640
graph, about 52 ms. Four in the 2176 graph cost about 158 ms, 40 ms each. On the host, one launch replaces four.
32 users, buckets 512,640, FRESH=2, K=4, pack graphs 1152,1664,2176, pool 32768, decode graphs 1 16 32: median first token
904 ms (mean 863, p90 1417), TPOT 16.7 ms, output 1572 tok/s. vLLM: 1577 ms, 29.0 ms. Blog SGLang: 1509 ms, 18.5 ms.
Of the last 60 prefill forwards, 28 held 4 requests, 4 held 3 and 28 held 1.
Device time of a 4-request pack in the 2176 graph, back to back at 32 users: 159-166 ms (ceiling 158), 40 ms a request.

1-16 users with packing (full buckets, FRESH=2, K=4, pool 16384, decode graphs 1 2 4 8 16, random 512, median first
token / TPOT, ms): 1: 69.2 / 6.50, 2: 90.3 / 9.39, 4: 163.3 / 9.87, 8: 374.7 / 10.11, 16: 508.0 / 13.68. FRESH=1
without packing, per-count servers: 73.7, 92.2, 168.5, 257.4, 467.8. vLLM: 89.6, 138.0, 221.1, 395.1, 755. Packing loses
at 8 and 16. Waves of 8 run as packs of 1, 1, 4 and 2: the pack's members all wait for its whole forward (160 ms), so
the early arrivals start later than they would one at a time. Its 23% device saving a request does not make up for
that until the queue is deep.
Pack check (8 random-id prompts of 130-900 tokens, one at a time and then all at once, two rounds, 48 greedy tokens):
15 of 16 streams match token for token. The 545-token prompt split at token 44 in one round and matched fully in the
other. Logprobs are off on this server, so the gap at the split could not be read.

### No-gather fresh mode alone, and the gate

Gate (one-row server, no parser; buckets 128..896, FRESH=2, packing flags set but no pack forms at one row): clip
71/72 (gap 0.125), image 99/99, text 105/106 (gap 0.062). Passes.
32 users, FRESH=2 without packing (pool 32768, decode graphs 1 16 32): median first token 910 ms, p90 1587, TPOT 16.8.
With packing 904 / 1417 / 16.7. The 32-user win is the gather's removal; packing only shortens the tail. One-user
probe on that server: 128 tokens n/a, 442 51.6 ms, 512 51.6, 530 64.0, 602 63.6, 1024 88.6; decode 6.6 ms a token.
Adaptive packing (MUSE_GLIMMER_PACK_MIN_WAITING=N: pack only on a pass that starts with N or more waiting) is written
and not yet measured.

### 6- and 13-user record config with FRESH=2 (no packing; decode graphs 1 6 13, pool 16384)

Check passes. Warm, per stream / total tok/s, record in brackets: text 6 users 103.8 / 609 (103.0 / 598), 13 users
88.7 / 1113 (87.3 / 1078); image 97.5 / 547 (95.2 / 520), 81.5 / 949 (75.9 / 834); clip 94.6 / 515 (88.6 / 446),
78.9 / 880 (68.9 / 698). First token warm: text 0.031 / 0.063 / 0.112 s at 1 / 6 / 13 users, image 0.074 / 0.190 /
0.379, clip 0.123 / 0.284 / 0.550. One user: decode 160.2 / 154.6 / 153.8 tok/s, same as before.

### One config for 1-32 users, adaptive packing (MUSE_GLIMMER_PACK_MIN_WAITING=8)

Server: buckets 128..896, FRESH=2, K=4, pack graphs 1152,1664,2176, min waiting 8, max-running 32, decode graphs
1 2 4 8 16 32, pool 32768. Random 512, median first token / TPOT, ms (vLLM in brackets): 1 user 67.1 / 6.50 (89.6),
2 87.2 / 9.39 (138.0), 4 157.8 / 9.86 (221.1), 8 254.7 / 10.67 (395.1), 16 444.1 / 13.30 (755), 32 897.9 / 16.13
(1577). Every cell wins, and 8 and 16 users are back at or below the earlier fresh runs without packing (257.4, 467.8).
Pack check (12 prompts at once, 4 rounds): 46 of 48 streams match token for token. The 545-token prompt split at token
35 in two rounds. HF eager (CPU, bf16) teacher-forced: the 35 earlier tokens all eager top-1; at the split both tokens
have log-prob -1.118, gap 0.000, an exact tie.
Commit 6bbd0ef on fork muse-glimmer-vision (FRESH=2, packing, the threshold, and the later-chunk bucket fix).

### Same config without packing, and the pick

Same server without the packing flags: 1 user 64.0 / 6.50, 2 86.7 / 9.39, 4 158.4 / 9.86, 8 252.9 / 10.70, 16 453.3 /
13.50, 32 905.9 / 16.77 (median first token / TPOT, ms). Every cell wins against vLLM, within noise of the packing run
(67.1, 87.2, 157.8, 254.7, 444.1, 897.9). Picked without packing: three fewer graphs to load, and token-for-token
the single-request path. Packing stays opt-in. Recipe 2dc9f3d on muse-glimmer-vision-docs-backup.
