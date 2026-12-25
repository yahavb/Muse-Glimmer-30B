"""Muse-Glimmer-30B serving benchmark over the OpenAI chat API (vLLM or SGLang, same requests).

Request shape as lbw-web's /api/describe: system "Reasoning strength: low", user [media, text],
temperature 0. Inputs (bench_inputs/): one 352x208 JPEG (image_url) and one 12-frame 16 fps
352x208 H.264 mp4 (video_url), both as base64 data URLs.

Modes:
  check   greedy answer for text, the image and the clip (no ignore_eos); keyword check and a
          prompt-token check (vision input really used); exit 1 on a miss.
  bench   streamed requests, max_tokens fixed with ignore_eos, at each concurrency C:
          cold = every request unique (a nonce in the text and a 2x2 marker pixel block in the media,
          so neither a prefix cache nor an encoder cache can hit), warm = the same request repeated.
          Per C: first-token time median / p90 (client side, includes queueing), decode tok/s per
          stream (tokens after the first / time after the first), total tok/s (all tokens / wall).
  vcost   vision cost: cold first-token time with the media minus cold first-token time of a
          text-only prompt padded to the same prompt token count (C=1).

The first streamed chunk (role or text) marks the first token: vLLM and SGLang both send it with
the first output. Server metrics (Prometheus /metrics) are diffed per phase when available.

  python3 scripts/muse_bench.py --url http://127.0.0.1:8000 --model Muse-Glimmer-30B \
      --check --bench --vcost --modes text,image,video --concurrency 1,6,13 --json /tmp/bench.json
"""
import argparse
import base64
import http.client
import json
import os
import queue
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_INPUTS = os.path.join(os.path.dirname(HERE), "bench_inputs")

SYSTEM = "Reasoning strength: low"
QUESTION = "In at most 12 words, what do you see?"          # lbw-web's describe question
TEXT_QUESTION = "In at most 12 words, describe a calm mountain lake."
CHECKS = {  # any one keyword must appear in the answer (lower case)
    "text": ["lake", "water", "mountain"],
    "image": ["tree", "lake", "water", "mountain"],
    "video": ["cat"],
}
MIN_PROMPT_TOKENS = {"image": 300, "video": 400}  # 391 / 520 vision tokens on vLLM

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8000")
p.add_argument("--model", default="Muse-Glimmer-30B")
p.add_argument("--inputs", default=DEF_INPUTS)
p.add_argument("--image", default="lake_352x208.jpg")
p.add_argument("--video", default="cat_12f_16fps_352x208.mp4")
p.add_argument("--modes", default="text,image,video")
p.add_argument("--concurrency", default="1,6,13")
p.add_argument("--max-tokens", type=int, default=256)
p.add_argument("--waves", type=int, default=2, help="requests per C = waves * C (at least --min-requests)")
p.add_argument("--min-requests", type=int, default=5)
p.add_argument("--check", action="store_true")
p.add_argument("--bench", action="store_true")
p.add_argument("--no-warm", action="store_true")
p.add_argument("--vcost", action="store_true")
p.add_argument("--vcost-runs", type=int, default=5)
p.add_argument("--label", default="")
p.add_argument("--json", default="")
p.add_argument("--timeout", type=float, default=1800)
args = p.parse_args()

U = urllib.parse.urlparse(args.url)
RESULTS = {"label": args.label, "url": args.url, "max_tokens": args.max_tokens, "check": {}, "bench": [],
           "vcost": {}, "metrics": []}


# ---------------------------------------------------------------- inputs

def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def read(name):
    return open(os.path.join(args.inputs, name), "rb").read()


MEDIA = {"image": read(args.image), "video": read(args.video)}
MIME = {"image": "image/jpeg", "video": "video/mp4"}
_variants = {"image": {}, "video": {}}
_FF = ffmpeg_exe()


def variant(mode, k):
    """Media with a 2x2 block at (0,0) in a colour from k: same size, different pixels (hash)."""
    if k in _variants[mode]:
        return _variants[mode][k]
    color = "0x%02x%02x%02x" % ((37 * k + 11) % 256, (91 * k + 7) % 256, (53 * k + 3) % 256)
    src = os.path.join(args.inputs, args.image if mode == "image" else args.video)
    out = None
    if _FF:
        suf = ".jpg" if mode == "image" else ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suf) as f:
            cmd = [_FF, "-v", "error", "-y", "-i", src, "-vf", f"drawbox=x=0:y=0:w=2:h=2:color={color}:t=fill"]
            cmd += (["-q:v", "3"] if mode == "image" else
                    ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "16", "-an"])
            subprocess.run(cmd + [f.name], check=True)
            out = open(f.name, "rb").read()
    elif mode == "image":
        import io
        from PIL import Image
        im = Image.open(src).convert("RGB")
        c = tuple(int(color[i:i + 2], 16) for i in (2, 4, 6))
        for x in (0, 1):
            for y in (0, 1):
                im.putpixel((x, y), c)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=90)
        out = b.getvalue()
    else:
        raise SystemExit("cold video variants need ffmpeg (PATH or pip install imageio-ffmpeg)")
    _variants[mode][k] = out
    return out


def body(mode, text, media=None, max_tokens=None, ignore_eos=True, stream=True):
    content = []
    if mode in ("image", "video"):
        url = f"data:{MIME[mode]};base64," + base64.b64encode(media if media is not None else MEDIA[mode]).decode()
        key = "image_url" if mode == "image" else "video_url"
        content.append({"type": key, key: {"url": url}})
    content.append({"type": "text", "text": text})
    b = {"model": args.model, "temperature": 0, "max_tokens": max_tokens or args.max_tokens,
         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}
    if ignore_eos:
        b["ignore_eos"] = True
    if stream:
        b["stream"] = True
        b["stream_options"] = {"include_usage": True}
    return b


def cold_request(mode, k, tag):
    nonce = f"[{tag}-{k}] "
    if mode == "text":
        return body(mode, nonce + TEXT_QUESTION)
    return body(mode, nonce + QUESTION, media=variant(mode, k))


def warm_request(mode):
    return body(mode, TEXT_QUESTION if mode == "text" else QUESTION)


# ---------------------------------------------------------------- HTTP

def conn():
    return http.client.HTTPConnection(U.hostname, U.port or 80, timeout=args.timeout)


def stream(b):
    """One streamed chat request -> timings, token counts, text."""
    c = conn()
    data = json.dumps(b).encode()
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        msg = r.read()[:500]
        c.close()
        return {"error": f"HTTP {r.status}: {msg!r}", "t0": t0}
    t_first = t_text = t_last = None
    usage, text, reasoning, chunks = {}, [], [], 0
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        ev = json.loads(payload)
        now = time.perf_counter()
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            if t_first is None:
                t_first = now
            s = d.get("content") or ""
            rs = d.get("reasoning_content") or d.get("reasoning") or ""
            if (s or rs) and t_text is None:
                t_text = now
            if s or rs:
                chunks += 1
            t_last = now
            text.append(s)
            reasoning.append(rs)
    c.close()
    t_end = time.perf_counter()
    n = usage.get("completion_tokens")
    out = {"t0": t0, "t_end": t_end, "ttft": (t_first - t0) if t_first else None,
           "ttft_text": (t_text - t0) if t_text else None, "completion_tokens": n,
           "prompt_tokens": usage.get("prompt_tokens"), "chunks": chunks,
           "text": "".join(text), "reasoning": "".join(reasoning)}
    if t_first and t_last and n and n > 1 and t_last > t_first:
        out["decode_tps"] = (n - 1) / (t_last - t_first)
    return out


def post(b):
    c = conn()
    c.request("POST", "/v1/chat/completions", body=json.dumps(b).encode(),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    raw = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {raw[:500]!r}")
    return json.loads(raw)


def scrape_metrics():
    try:
        c = conn()
        c.request("GET", "/metrics")
        r = c.getresponse()
        raw = r.read().decode(errors="replace")
        c.close()
        if r.status != 200:
            return {}
    except Exception:
        return {}
    vals = {}
    for line in raw.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-\d.eE+naNinf]+)$", line)
        if not m:
            continue
        name = m.group(1)
        if not (name.endswith("_sum") or name.endswith("_count")):
            continue
        if not re.search(r"first_token|prefill|queue|encoder|vision|mm_|inter_token|time_per_output|e2e", name):
            continue
        try:
            vals[name] = vals.get(name, 0.0) + float(m.group(3))
        except ValueError:
            pass
    return vals


def metrics_diff(before, after):
    out = {}
    for k, v in after.items():
        if k.endswith("_sum"):
            base = k[:-4]
            dc = after.get(base + "_count", 0) - before.get(base + "_count", 0)
            ds = v - before.get(k, 0)
            if dc > 0:
                out[base] = {"mean_s": ds / dc, "count": dc}
    return out


# ---------------------------------------------------------------- stats

def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------- phases

def run_level(reqs, c):
    """Send reqs with at most c in flight; return per-request results and the wall time."""
    q = queue.Queue()
    for i, b in enumerate(reqs):
        q.put((i, b))
    res = [None] * len(reqs)

    def worker():
        while True:
            try:
                i, b = q.get_nowait()
            except queue.Empty:
                return
            try:
                res[i] = stream(b)
            except Exception as e:  # noqa: BLE001
                res[i] = {"error": repr(e)}

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker) for _ in range(c)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return res, time.perf_counter() - t0


def summarize(mode, c, kind, res, wall):
    ok = [r for r in res if r and "error" not in r]
    errs = [r["error"] for r in res if r and "error" in r]
    toks = [r["completion_tokens"] or 0 for r in ok]
    row = {"mode": mode, "c": c, "kind": kind, "n": len(res), "ok": len(ok), "errors": errs[:3],
           "ttft_med": med([r["ttft"] for r in ok]), "ttft_p90": pct([r["ttft"] for r in ok], 0.9),
           "ttft_text_med": med([r["ttft_text"] for r in ok]),
           "decode_tps_med": med([r.get("decode_tps") for r in ok]),
           "decode_tps_min": min([r["decode_tps"] for r in ok if r.get("decode_tps")], default=None),
           "total_tps": sum(toks) / wall if wall else None, "wall_s": wall,
           "tokens_each": sorted(set(toks)), "prompt_tokens": sorted({r["prompt_tokens"] for r in ok})}
    print(f"  {mode:5s} C={c:<2d} {kind:4s} n={len(ok)}/{len(res)} first-token med {f(row['ttft_med'])} s "
          f"p90 {f(row['ttft_p90'])} s (first text {f(row['ttft_text_med'])} s) | decode/stream med "
          f"{f(row['decode_tps_med'], 2)} min {f(row['decode_tps_min'], 2)} tok/s | total {f(row['total_tps'], 2)} "
          f"tok/s | wall {wall:.2f} s | tokens {row['tokens_each']} | prompt tokens {row['prompt_tokens']}"
          + (f" | ERRORS {errs[:2]}" if errs else ""), flush=True)
    return row


def check():
    print("════════ CORRECTNESS (greedy, no ignore_eos) ════════", flush=True)
    good = True
    for mode in ("text", "image", "video"):
        q = TEXT_QUESTION if mode == "text" else QUESTION
        t0 = time.perf_counter()
        try:
            r = post(body(mode, q, ignore_eos=False, stream=False))
        except Exception as e:  # noqa: BLE001
            print(f"  {mode}: REQUEST FAILED {e}")
            good = False
            continue
        dt = time.perf_counter() - t0
        msg = r["choices"][0]["message"]
        ans = (msg.get("content") or "").strip()
        rsn = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        u = r.get("usage") or {}
        hit = any(k in ans.lower() for k in CHECKS[mode])
        enough = u.get("prompt_tokens", 0) >= MIN_PROMPT_TOKENS.get(mode, 0)
        verdict = "PASS" if hit and enough else "FAIL"
        good &= verdict == "PASS"
        print(f"  {mode}: {verdict} | {dt:.2f} s | prompt {u.get('prompt_tokens')} completion "
              f"{u.get('completion_tokens')} tokens | finish {r['choices'][0].get('finish_reason')}")
        print(f"    answer   : {ans!r}")
        print(f"    reasoning: {rsn[:300]!r}")
        RESULTS["check"][mode] = {"verdict": verdict, "answer": ans, "reasoning": rsn, "usage": u, "seconds": dt}
    print(f"CHECK {'PASS' if good else 'FAIL'}", flush=True)
    return good


def bench(modes, levels):
    print(f"════════ BENCH (max_tokens {args.max_tokens}, ignore_eos, {args.label}) ════════", flush=True)
    counter = [0]
    for mode in modes:
        # untimed warmup at C=1 (compiles nothing new if the check ran; fills the processor)
        stream(warm_request(mode))
        for c in levels:
            n = max(args.waves * c, args.min_requests)
            reqs = []
            for _ in range(n):
                counter[0] += 1
                reqs.append(cold_request(mode, counter[0], f"{args.label or 'b'}{c}"))
            m0 = scrape_metrics()
            res, wall = run_level(reqs, c)
            row = summarize(mode, c, "cold", res, wall)
            row["server_metrics"] = metrics_diff(m0, scrape_metrics())
            RESULTS["bench"].append(row)
            if not args.no_warm:
                m0 = scrape_metrics()
                res, wall = run_level([warm_request(mode) for _ in range(n)], c)
                row = summarize(mode, c, "warm", res, wall)
                row["server_metrics"] = metrics_diff(m0, scrape_metrics())
                RESULTS["bench"].append(row)
    for row in RESULTS["bench"]:
        for k, v in sorted(row["server_metrics"].items()):
            print(f"  server {row['mode']} C={row['c']} {row['kind']}: {k} mean {v['mean_s']:.4f} s (n={v['count']:g})")


def vcost():
    print("════════ VISION COST (C=1, cold) ════════", flush=True)
    base = post(body("text", "[x] " + QUESTION, max_tokens=1, ignore_eos=False, stream=False))["usage"]["prompt_tokens"]
    counter = [100000]
    text_rows = {}
    for mode in ("image", "video"):
        runs = []
        for _ in range(args.vcost_runs):
            counter[0] += 1
            runs.append(stream(cold_request(mode, counter[0], "vc")))
        target = runs[0]["prompt_tokens"]
        # text-only prompt padded to the same prompt token count
        n = max(0, target - base)
        got = None
        for _ in range(6):
            filler = " ".join(["the"] * n)
            got = post(body("text", f"[x] {filler} {QUESTION}", max_tokens=1, ignore_eos=False,
                            stream=False))["usage"]["prompt_tokens"]
            if got == target:
                break
            n = max(0, n + (target - got))
        filler = " ".join(["the"] * n)
        truns = []
        for _ in range(args.vcost_runs):
            counter[0] += 1
            truns.append(stream(body("text", f"[vt-{counter[0]}] {filler} {QUESTION}")))
        mm = med([r["ttft"] for r in runs])
        tt = med([r["ttft"] for r in truns])
        text_rows[mode] = tt
        out = {"media_prompt_tokens": target, "text_prompt_tokens": truns[0]["prompt_tokens"],
               "media_ttft_med": mm, "text_ttft_med": tt, "vision_cost": (mm - tt) if mm and tt else None,
               "media_ttft_all": [r["ttft"] for r in runs], "text_ttft_all": [r["ttft"] for r in truns]}
        RESULTS["vcost"][mode] = out
        print(f"  {mode}: {target} prompt tokens: first token {f(mm)} s with media vs {f(tt)} s text-only "
              f"({out['text_prompt_tokens']} tokens) -> vision cost {f(out['vision_cost'])} s", flush=True)


def main():
    modes = [m for m in args.modes.split(",") if m]
    levels = [int(x) for x in args.concurrency.split(",") if x]
    ok = True
    if args.check:
        ok = check()
        if not ok:
            print("correctness check failed: not benchmarking")
    if ok and args.vcost:
        vcost()
    if ok and args.bench:
        bench(modes, levels)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(RESULTS, fh, indent=1)
        print(f"results: {args.json}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
