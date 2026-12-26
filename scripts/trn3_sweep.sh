#!/bin/bash
# Muse-Glimmer-30B on trn3 (TP=16 on 4 devices, LNC2): the blog's text, image and video measurements for one stack,
# one server per user count C, built for C. Run inside the job pods of muse-glimmer-30b-sglang-trn3-bench-job.yaml and
# muse-glimmer-30b-vllm-trn3-bench-job.yaml (same node, same clients, same inputs).
#
#   trn3_sweep.sh sglang|vllm      the sweep (CS="1 2 4 8 16 32"), then a one-row server without the reasoning
#                                  parser for the eager gate (muse_gate.py)
#   ONLY_POPE=1 trn3_sweep.sh sglang|vllm   POPE alone on a one-row server
#   trn3_sweep.sh score            HF eager (CPU, bf16) teacher-forced over both stacks' gate replies (image, clip)
#
# Per C: text load (sglang.bench_serving / vllm bench serve: random tokens, 512 in, 256 out, 4C prompts, at most C in
# flight), image and clip load (muse_bench.py: 4C cold requests, at most C in flight, 256 tokens, ignore_eos), GSM8K
# (100, 5-shot) at C = 1, 8, 16, 32. At C=1 also: the text client (time to first token, decode, 256-token answer),
# the media check and vision cost (muse_bench.py --check --vcost) and POPE (pope_subset.py, 100 yes + 100 no).
# Before each measurement the node's 1-minute load must fall below LOAD_MAX (other users' pods share the CPUs); every
# reading is logged in events.log. Results go to $RUN_DIR; a C with a done marker is skipped on a rerun.
set -uo pipefail
STACK=$1
REPO=$(cd "$(dirname "$0")/.." && pwd)
RUN=${RUN_DIR:?}
CS=${CS:-1 2 4 8 16 32}
LOAD_MAX=${LOAD_MAX:-80}
mkdir -p "$RUN"
MODEL_DIR=$(ls -d "$HF_HOME"/hub/models--meta-models--Muse-Glimmer-30B/snapshots/* 2>/dev/null | head -1)
[ -n "$MODEL_DIR" ] || MODEL_DIR=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("meta-models/Muse-Glimmer-30B"))')
SCRIPTS=$REPO/scripts
INPUTS=$REPO/bench_inputs

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$RUN/events.log"; }
waitload() {  # $1 what is about to run
  local i
  for i in $(seq 240); do awk -v m="$LOAD_MAX" '{exit !($1 < m)}' /proc/loadavg && break; sleep 5; done
  log "node ${NODE_NAME:-?} load $(cut -d' ' -f1-3 /proc/loadavg) before $1"
}

if [ "$STACK" = sglang ]; then PORT=30000; else PORT=8000; fi
URL=http://127.0.0.1:$PORT

serve() {  # $1 C, $2 parser 1/0, $3 log
  local c=$1 parser=$2 slog=$3
  if [ "$STACK" = sglang ]; then
    local graphs pool
    case $c in 1) graphs="1";; 2) graphs="1 2";; 4) graphs="1 2 4";; *) graphs="1 $((c / 2)) $c";; esac
    pool=16384; [ "$c" -gt 16 ] && pool=32768
    local pargs=()
    [ "$parser" = 1 ] && pargs=(--reasoning-parser muse --default-chat-template-kwargs '{"reasoning_strength": "low"}')
    # shellcheck disable=SC2086
    python3 -m sglang.launch_server --model-path "$MODEL_DIR" --served-model-name Muse-Glimmer-30B \
      --host 127.0.0.1 --port $PORT --tp-size 16 --context-length 2048 --chunked-prefill-size 1024 \
      --max-running-requests "$c" --cuda-graph-bs-decode $graphs --max-total-tokens $pool \
      --mem-fraction-static 0.6 --disable-radix-cache "${pargs[@]}" > "$slog" 2>&1 &
    log "sglang server C=$c parser=$parser decode graphs [$graphs] KV pool $pool tokens: pid $!"
  else
    local blocks=$((256 * c + 256)) enc=16
    [ "$c" -gt 4 ] && enc=$((4 * c))
    local pargs=()
    [ "$parser" = 1 ] && pargs=(--reasoning-parser muse_glimmer --default-chat-template-kwargs '{"reasoning_strength": "low"}')
    vllm serve "$MODEL_DIR" --served-model-name meta-models/Muse-Glimmer-30B Muse-Glimmer-30B \
      --host 127.0.0.1 --port $PORT --tensor-parallel-size 16 --max-model-len 2048 \
      --max-num-seqs "$c" --max-num-batched-tokens 1024 --num-gpu-blocks-override $blocks \
      --limit-mm-per-prompt '{"image": 1, "video": 1}' --media-io-kwargs '{"video": {"num_frames": -1}}' \
      --no-enable-prefix-caching "${pargs[@]}" \
      --additional-config "{\"neuron_config\": {\"num_batched_tokens_buckets\": [1024], \"num_seqs_buckets\": [$c]}, \"encoder_neuron_config\": {\"encoder_attention_block_size\": 1024, \"num_encoder_input_buckets\": [1024, 1564, 1632, 2080], \"encoder_cache_num_blocks\": $enc}}" \
      > "$slog" 2>&1 &
    log "vllm server C=$c parser=$parser seq bucket [$c] KV blocks $blocks encoder cache blocks $enc: pid $!"
  fi
  SERVER=$!
  local t0; t0=$(date +%s)
  for _ in $(seq 1 720); do
    curl -sf $URL/health >/dev/null 2>&1 && { log "server C=$c ready after $(( $(date +%s) - t0 )) s"; return 0; }
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 10
  done
  log "server C=$c FAILED to start after $(( $(date +%s) - t0 )) s"
  { grep -n -m1 -A40 "Traceback" "$slog"; grep -nE "Error|error:|refus" "$slog" | head -30; tail -30 "$slog"; } \
    > "$RUN/error_c$c.txt" 2>/dev/null
  cat "$RUN/error_c$c.txt" | head -80
  stop
  return 1
}

stop() {
  [ -n "${SERVER:-}" ] && kill "$SERVER" 2>/dev/null
  wait "$SERVER" 2>/dev/null
  pkill -f "sglang.launch_server" 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; pkill -f "sglang::" 2>/dev/null
  sleep 15
  SERVER=
}

text_load() {  # $1 C
  local c=$1 n=$((4 * $1))
  waitload "text load C=$c"
  if [ "$STACK" = sglang ]; then
    python3 -m sglang.bench_serving --backend sglang --host 127.0.0.1 --port $PORT --model "$MODEL_DIR" \
      --dataset-name random-ids --random-input-len 512 --random-output-len 256 --random-range-ratio 1 \
      --num-prompts $n --max-concurrency $c --seed 1 --output-file "$RUN/text_load_c$c.jsonl" \
      > "$RUN/text_load_c$c.txt" 2>&1 || log "text load C=$c FAILED"
  else
    vllm bench serve --backend vllm --base-url $URL --model Muse-Glimmer-30B --tokenizer "$MODEL_DIR" \
      --dataset-name random --random-input-len 512 --random-output-len 256 --ignore-eos \
      --num-prompts $n --max-concurrency $c --seed 1 --save-result --result-dir "$RUN" \
      --result-filename "text_load_c$c.json" > "$RUN/text_load_c$c.txt" 2>&1 || log "text load C=$c FAILED"
  fi
  grep -E "Successful|Output token throughput|Median TPOT|Median TTFT|Mean TPOT" "$RUN/text_load_c$c.txt" | sed "s/^/  text C=$c: /"
  log "load after text C=$c: $(cut -d' ' -f1-3 /proc/loadavg)"
}

media_load() {  # $1 C
  local c=$1
  waitload "image + clip load C=$c"
  python3 "$SCRIPTS/muse_bench.py" --url $URL --model Muse-Glimmer-30B --inputs "$INPUTS" --max-tokens 256 \
    --bench --no-warm --modes image,video --concurrency "$c" --waves 4 --min-requests 4 --label "c$c" \
    --json "$RUN/media_c$c.json" > "$RUN/media_c$c.txt" 2>&1 || log "media load C=$c FAILED"
  grep -E "^  (image|video)" "$RUN/media_c$c.txt"
  log "load after media C=$c: $(cut -d' ' -f1-3 /proc/loadavg)"
}

gsm8k() {  # $1 C; gsm8k_trace.py: the gsm8k_openai.py prompts and last-integer rule, with each answer's text kept
  local c=$1 par=$1
  [ "$c" = 1 ] && par=8
  waitload "GSM8K C=$c"
  python3 "$SCRIPTS/gsm8k_trace.py" --url $URL --parallel $par --no-serial --data /cache/gsm8k_test.jsonl \
    --out "$RUN/gsm8k_c$c.json" > "$RUN/gsm8k_c$c.txt" 2>&1 || log "GSM8K C=$c FAILED"
  tail -1 "$RUN/gsm8k_c$c.txt"
}

one_row_extras() {
  waitload "text client"
  python3 "$SCRIPTS/sglang_text_client.py" --url $URL --model Muse-Glimmer-30B --max-tokens 256 --runs 4 \
    --label "$STACK" --dump "$RUN/answers_text.json" > "$RUN/text_client.txt" 2>&1 || log "text client FAILED"
  grep -E "SUMMARY|TEXT CLIENT|greedy repeat" "$RUN/text_client.txt"
  waitload "media check + vision cost"
  python3 "$SCRIPTS/muse_bench.py" --url $URL --model Muse-Glimmer-30B --inputs "$INPUTS" --max-tokens 256 \
    --check --vcost --label c1 --json "$RUN/check_vcost.json" > "$RUN/check_vcost.txt" 2>&1 || log "check FAILED"
  grep -E "PASS|FAIL|answer|vision cost" "$RUN/check_vcost.txt"
}

pope() {
  # VLMEvalKit's POPE TSV (its host's certificate does not verify; the md5 is checked instead)
  [ -s /cache/pope/POPE.tsv ] || { mkdir -p /cache/pope; curl -skfL -o /cache/pope/POPE.tsv.part \
    https://opencompass.openxlab.space/utils/VLMEval/POPE.tsv \
    && echo "c12f5acb142f2ef1f85a26ba2fbe41d5  /cache/pope/POPE.tsv.part" | md5sum -c - \
    && mv /cache/pope/POPE.tsv.part /cache/pope/POPE.tsv; }
  waitload "POPE subset"
  python3 "$SCRIPTS/pope_subset.py" --url $URL --model Muse-Glimmer-30B --tsv /cache/pope/POPE.tsv \
    --n-pos 100 --n-neg 100 --nproc 1 > "$RUN/pope.txt" 2>&1 || log "POPE FAILED"
  grep -E "POPE-SUBSET RESULT|ABORTED" "$RUN/pope.txt"
}

if [ "$STACK" = score ]; then
  # HF eager reference (CPU, bf16) teacher-forced over each stack's gate replies: where the served tokens are the
  # eager model's top-1, and the log-probability gap where they are not
  REFS=/cache/mg-muse/ref
  for s in sglang vllm; do
    g=${SCORE_ROOT:?}/$s/gate.json
    [ -s "$g" ] || { log "no gate replies for $s ($g)"; continue; }
    for m in image video; do
      med=$INPUTS/lake_352x208.jpg; [ $m = video ] && med=$INPUTS/cat_12f_16fps_352x208.mp4
      log "eager score $s $m"
      TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$SCRIPTS/muse_eager_ref.py" --model-dir "$MODEL_DIR" --mode $m \
        --media "$med" --score "$g" --out "$SCORE_ROOT/$s/score_$m.json" 2>&1 | grep -vE "Warning|warn" | tail -2
    done
  done
  # GSM8K answers that differ between 1 and 8 in flight (gsm8k_trace.py): eager log-probabilities at the first different token
  t=${SCORE_ROOT}/sglang
  if [ -s "$t/gsm8k_trace_p1.json" ] && [ -s "$t/gsm8k_trace_p8.json" ]; then
    log "eager gap for GSM8K answers that differ between 1 and 8 in flight"
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 "$SCRIPTS/gsm8k_eager_gap.py" --model-dir "$MODEL_DIR" \
      "$t/gsm8k_trace_p1.json" "$t/gsm8k_trace_p8.json" --out "$t/gsm8k_eager_gap.json" 2>&1 | grep -vE "Warning|warn" | tail -12
  fi
  ls -la "$REFS" 2>/dev/null
  exit 0
fi

if [ "${ONLY_POPE:-0}" = 1 ]; then  # POPE alone, on the one-row server with the reasoning parser
  serve 1 1 "$RUN/server_pope.log" && { pope; waitload "GSM8K trace, 1 in flight"
    python3 "$SCRIPTS/gsm8k_trace.py" --url $URL --parallel 1 --data /cache/gsm8k_test.jsonl --out "$RUN/gsm8k_trace_p1.json"; stop; }
  # the same 100 questions with 8 in flight on the 8-user server, to compare each answer with the one-request run
  serve 8 1 "$RUN/server_trace8.log" && { waitload "GSM8K trace, 8 in flight"
    python3 "$SCRIPTS/gsm8k_trace.py" --url $URL --parallel 8 --data /cache/gsm8k_test.jsonl --out "$RUN/gsm8k_trace_p8.json"; stop; }
  python3 "$SCRIPTS/gsm8k_trace.py" --compare "$RUN/gsm8k_trace_p1.json" "$RUN/gsm8k_trace_p8.json" | tee "$RUN/gsm8k_trace_compare.txt"
  log "DONE $STACK POPE"
  exit 0
fi

log "START $STACK on node ${NODE_NAME:-?}; C levels: $CS; model $MODEL_DIR"
for c in $CS; do
  [ -f "$RUN/done_c$c" ] && { log "C=$c done before, skipped"; continue; }
  serve "$c" 1 "$RUN/server_c$c.log" || continue
  if [ "$c" = 1 ]; then one_row_extras; fi
  text_load "$c"
  media_load "$c"
  case $c in 1|8|16|32) gsm8k "$c";; esac
  if [ "$c" = 1 ]; then pope; fi
  stop
  touch "$RUN/done_c$c"
done

if [ ! -f "$RUN/done_gate" ]; then
  # one-row server without the reasoning parser, so the reply keeps its reasoning channel for the token compare
  if serve 1 0 "$RUN/server_gate.log"; then
    waitload "gate"
    python3 "$SCRIPTS/muse_gate.py" --url $URL --model Muse-Glimmer-30B --inputs "$INPUTS" --modes image,video,text \
      --max-tokens 128 --runs 2 --ref-dir /cache/mg-muse/ref --out "$RUN/gate.json" > "$RUN/gate.txt" 2>&1
    grep -E "^GATE" "$RUN/gate.txt"
    stop
    touch "$RUN/done_gate"
  fi
fi
log "DONE $STACK"
