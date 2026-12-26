"""The blog's SGLang-vs-vLLM figures from the trn3 sweep (summarize.py --json), in the style of docs/figures.
Every number comes from the json.

  python3 results/trn3-text-image-video/summarize.py --json /tmp/s.json
  python3 results/trn3-text-image-video/figures.py /tmp/s.json docs/figures
"""
import json
import sys

R = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
BG, INK, MUTED, FAINT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SG, VL = "#eb6834", "#2a78d6"
FONT = "-apple-system,Segoe UI,Helvetica,Arial,sans-serif"
CS = ["1", "2", "4", "8", "16", "32"]


def head(w, h, label):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="{FONT}" '
            f'role="img" aria-label="{label}">', f'<rect width="{w}" height="{h}" fill="{BG}"/>']


def text(x, y, s, size=11, fill=FAINT, anchor=None, weight=None, extra=""):
    a = f' text-anchor="{anchor}"' if anchor else ""
    wt = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}"{wt} fill="{fill}"{a}{extra}>{s}</text>'


def bar(x0, w, y_top, base, color, title):
    r = 4
    return (f'<path d="M{x0:.1f},{base} V{y_top + r:.1f} Q{x0:.1f},{y_top:.1f} {x0 + r:.1f},{y_top:.1f} H{x0 + w - r:.1f} '
            f'Q{x0 + w:.1f},{y_top:.1f} {x0 + w:.1f},{y_top + r:.1f} V{base} Z" fill="{color}"><title>{title}</title></path>')


# ---------------------------------------------------------------- one request: decode tok/s, text / image / clip
def decode_chart():
    sg, vl = R["sglang"], R["vllm"]
    groups = [("text", sg["client"]["decode"], vl["client"]["decode"]),
              ("image", sg["levels"]["1"]["media"]["image"]["per_user"], vl["levels"]["1"]["media"]["image"]["per_user"]),
              ("12-frame clip", sg["levels"]["1"]["media"]["video"]["per_user"],
               vl["levels"]["1"]["media"]["video"]["per_user"])]
    W, H, L, Rr, T, B = 680, 370, 64, 656, 70, 324
    ymax = 200
    sy = lambda v: B - (B - T) * v / ymax  # noqa: E731
    gains = [s / v - 1 for _, s, v in groups]
    lo, hi = round(100 * min(gains)), round(100 * max(gains))
    title = f"SGLang decodes {lo}-{hi}% faster than vLLM, text, image and video" if lo != hi else \
        f"SGLang decodes {lo}% faster than vLLM, text, image and video"
    label = "Decode tokens per second, one request, trn3 TP=16. " + "; ".join(
        f"{g}: vLLM {v:.2f}, SGLang {s:.2f} ({100 * (s / v - 1):+.0f}%)" for g, s, v in groups)
    o = head(W, H, label)
    o.append(text(L, 24, title, 15, INK, weight="600"))
    o.append(text(L, 42, "Muse-Glimmer-30B on trn3, TP=16 (4 devices), tokens per second, one request, 256-token answer",
                  12, MUTED))
    for v in range(0, ymax + 1, 25):
        y = sy(v)
        o.append(f'<line x1="{L}" x2="{Rr}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(text(L - 8, y + 4, str(v), anchor="end"))
    o.append(f'<rect x="{L}" y="54" width="10" height="10" rx="2" fill="{VL}"/>' + text(L + 15, 63, "vLLM", 12, INK))
    o.append(f'<rect x="{L + 90}" y="54" width="10" height="10" rx="2" fill="{SG}"/>' + text(L + 105, 63, "SGLang", 12, INK))
    gw = (Rr - L) / 3
    for i, (g, s, v) in enumerate(groups):
        cx = L + gw * (i + 0.5)
        o.append(bar(cx - 74, 72, sy(v), B, VL, f"vLLM, {g}: {v:.2f} tok/s"))
        o.append(text(cx - 38, sy(v) - 6, f"{v:.1f}", 12, INK, "middle"))
        o.append(bar(cx + 2, 72, sy(s), B, SG, f"SGLang, {g}: {s:.2f} tok/s"))
        o.append(text(cx + 38, sy(s) - 6, f"{s:.1f}", 12, INK, "middle"))
        o.append(text(cx + 38, sy(s) - 22, f"{100 * (s / v - 1):+.0f}%", 13, INK, "middle", "600"))
        o.append(text(cx, B + 20, g, 12, MUTED, "middle"))
    o.append(f'<line x1="{L}" x2="{Rr}" y1="{B}" y2="{B}" stroke="{FAINT}" stroke-width="1"/>')
    o.append("</svg>")
    open(f"{OUT}/sglang-vs-vllm-decode.svg", "w").write("\n".join(o))


# ---------------------------------------------------------------- load: total tok/s against tok/s per user
def pts(stack, mode):
    out = []
    for c in CS:
        L = R[stack]["levels"][c]
        d = L["text"] if mode == "text" else L["media"].get(mode, {})
        if d.get("total") and d.get("per_user"):
            out.append((c, d["per_user"], d["total"]))
    return out


def load_chart(name, title, sub, series, xr, yr, ystep, notes, xlabel="tokens per second per user (median decode speed of a request)"):
    W, H, L, Rr, T, B = 680, 470, 72, 650, 78, 380
    sx = lambda v: L + (Rr - L) * (v - xr[0]) / (xr[1] - xr[0])  # noqa: E731
    sy = lambda v: B - (B - T) * (v - yr[0]) / (yr[1] - yr[0])  # noqa: E731
    label = "Total output tokens per second against tokens per second per user, trn3 TP=16. " + "; ".join(
        f"{nm} C={c}: {tot:.0f} total, {pu:.0f} per user" for nm, _, _, ps in series for c, pu, tot in ps)
    o = head(W, H, label)
    o.append(text(72, 24, title, 15, INK, weight="600"))
    o.append(text(72, 42, sub, 12, MUTED))
    v = yr[0]
    while v <= yr[1] + 1e-9:
        y = sy(v)
        o.append(f'<line x1="72" x2="650" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>' + text(64, y + 4, f"{v:.0f}", anchor="end"))
        v += ystep
    for v in range(int(xr[0]), int(xr[1]) + 1, 20 if xr[1] - xr[0] > 100 else 10):
        o.append(text(sx(v), 398, str(v), anchor="middle"))
    o.append(f'<line x1="72" x2="650" y1="380" y2="380" stroke="{FAINT}"/>')
    o.append(text(361, 418, xlabel, 12, MUTED, "middle"))
    o.append(text(18, (T + B) / 2, "total output tokens per second", 12, MUTED, "middle",
                  extra=f' transform="rotate(-90 18 {(T + B) / 2:.1f})"'))
    lx = 360 if len(series) == 2 else 200
    for nm, color, dash, ps in series:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o.append(f'<polyline points="{" ".join(f"{sx(pu):.1f},{sy(tot):.1f}" for _, pu, tot in ps)}" fill="none" '
                 f'stroke="{color}" stroke-width="2"{d}/>')
        right = color == SG
        for c, pu, tot in ps:
            o.append(f'<circle cx="{sx(pu):.1f}" cy="{sy(tot):.1f}" r="5" fill="{color}" stroke="{BG}" stroke-width="2">'
                     f'<title>{nm}, C={c}: {tot:.2f} tok/s total, {pu:.1f} tok/s per user</title></circle>')
            if nm.startswith(("SGLang", "vLLM")) and (len(series) == 2 or "image" in nm):
                dy = -8 if (right or len(series) > 2) else 16
                o.append(text(sx(pu) + (8 if right else -8), sy(tot) + dy, f"C={c}", 11, MUTED,
                              None if right else "end"))
        o.append(f'<rect x="{lx}" y="54" width="10" height="10" rx="2" fill="{color}"/>' + text(lx + 15, 63, nm, 12, INK))
        lx += 75 if len(nm) < 8 else 112
    for i, n in enumerate(notes):
        o.append(text(72, 440 + 16 * i, n))
    o.append("</svg>")
    open(f"{OUT}/{name}", "w").write("\n".join(o))


g = {s: {c: R[s]["levels"][c]["gsm8k"] for c in ("8", "16", "32")} for s in ("sglang", "vllm")}
gs = lambda s: ", ".join("-" if g[s][c] is None else f"{g[s][c]['acc']:.2f}" for c in ("8", "16", "32"))  # noqa: E731
ts, tv = pts("sglang", "text"), pts("vllm", "text")
ymax = max(t for _, _, t in ts + tv)
xmax = max(p for _, p, _ in ts + tv)
load_chart("sglang-vs-vllm-load.svg", "More users per server: SGLang serves more tokens at every load",
           "Muse-Glimmer-30B text on trn3, TP=16 (4 devices); 512-token prompt, 256-token answer; C = users at once",
           [("SGLang", SG, None, ts), ("vLLM", VL, None, tv)], (20, 20 * (int(xmax / 20) + 1)),
           (0, 200 * (int(ymax / 200) + 1)), 200,
           ["Up and to the right is better. One server per C for both, on one node. SGLang: sglang-neuron fb5c50b.",
            f"GSM8K-100 under load (C=8 to 32): SGLang {gs('sglang')}, vLLM {gs('vllm')}; a tie within noise."],
           xlabel="tokens per second per user (from median time per output token)")
ms = [("SGLang image", SG, None, pts("sglang", "image")), ("SGLang clip", SG, "5 4", pts("sglang", "video")),
      ("vLLM image", VL, None, pts("vllm", "image")), ("vLLM clip", VL, "5 4", pts("vllm", "video"))]
allp = [p for *_, ps in ms for p in ps]
load_chart("sglang-vs-vllm-load-media.svg", "Image and video under load: SGLang ahead at every load",
           "Muse-Glimmer-30B on trn3, TP=16; one 352x208 JPEG or a 12-frame clip per request, 256-token answer",
           ms, (0, 20 * (int(max(p for _, p, _ in allp) / 20) + 1)),
           (0, 200 * (int(max(t for _, _, t in allp) / 200) + 1)), 200,
           ["Every request unique (no prefix or encoder cache hit); 4C requests, C at once. SGLang: sglang-neuron fb5c50b.",
            f"Solid: image ({min(R['sglang']['levels']['1']['media']['image']['prompt_tokens'])} prompt tokens), dashed: clip "
            f"({min(R['sglang']['levels']['1']['media']['video']['prompt_tokens'])} prompt tokens). One server per C, as for text."])
decode_chart()
