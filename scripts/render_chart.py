#!/usr/bin/env python3
"""Render crisp PNG benchmark chart via pure pixel-exact SVG -> WeasyPrint PDF -> pdftoppm PNG."""
import pathlib, subprocess, tempfile

OUT_PNG = pathlib.Path(__file__).resolve().parent.parent / "assets" / "benchmarks.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

# Exact verified medians (512-token cold sweeps on 4x NVIDIA DGX Spark, switchless RoCE ring)
SERIES = [
    ("vLLM (matched)", "#64748b", [26.0, 40.0, 67.0, 107.0], 2000),
    ("Base Flare (40 SMs)", "#38bdf8", [35.6, 60.5, 95.3, 151.4], 2245),
    ("Flare Lossless + 48 SMs", "#818cf8", [38.5, 60.9, 100.3, 161.1], 2773),
    ("DGPP (reference)", "#f59e0b", [41.4, 66.1, 104.2, 147.7], 2080),
    ("Flare + MXFP8 GDP (48 SMs)", "#22c55e", [44.6, 69.2, 111.4, 169.5], 2922),
]
CONCURRENCIES = ["1 Stream", "2 Streams", "4 Streams", "8 Streams"]

W, H = 1600, 840
FONT = "DejaVu Sans, sans-serif"

svg = [
    f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" xmlns="http://www.w3.org/2000/svg">',
    f'<rect width="{W}" height="{H}" fill="#0b1120"/>',
]

# Header title & subtitle
svg.append(f'<text x="48" y="68" fill="#f8fafc" font-size="32" font-weight="700" font-family="{FONT}">Mistral 5 Flash (422B) on 4x NVIDIA DGX Spark</text>')
svg.append(f'<text x="48" y="98" fill="#94a3b8" font-size="15.5" font-family="{FONT}">Switchless 200GbE RoCE Ring (TP4, GB10 SM121) | Flare Zero-Custom-Kernel Stack (PRs #1302, #552, #630, #631)</text>')

# Header KPI pills (right-aligned inside x=1010..1552)
pills = [
    (1012, 168, "53.1 ms", "1s GPU / round (-19.9%)"),
    (1194, 168, "40 -> 48 SMs", "Driver R580 unlock (#1302)"),
    (1376, 176, "50/50 & 15/15", "GSM8K & Vision + 640p parity"),
]
for px, pw, pval, plbl in pills:
    svg.append(f'<rect x="{px}" y="34" width="{pw}" height="68" rx="10" fill="#111c33" stroke="#1e3a5f" stroke-width="1.2"/>')
    svg.append(f'<text x="{px + pw/2:.1f}" y="66" text-anchor="middle" fill="#22c55e" font-size="20" font-weight="700" font-family="{FONT}">{pval}</text>')
    svg.append(f'<text x="{px + pw/2:.1f}" y="88" text-anchor="middle" fill="#94a3b8" font-size="10.8" font-family="{FONT}">{plbl}</text>')

# Divider line
svg.append('<line x1="48" y1="120" x2="1552" y2="120" stroke="#1e293b" stroke-width="1.2"/>')

# Legend row (single clean horizontal row)
leg_positions = [48, 224, 434, 678, 882]
for (label, color, _, _), lx in zip(SERIES, leg_positions):
    svg.append(f'<rect x="{lx}" y="139" width="14" height="14" rx="3" fill="{color}"/>')
    svg.append(f'<text x="{lx + 22}" y="151" fill="#e2e8f0" font-size="14" font-weight="{"700" if color=="#22c55e" else "500"}" font-family="{FONT}">{label}</text>')

# Left card: Decode Throughput (x=48..1018, w=970, y=174..766, h=592)
svg.append('<rect x="48" y="174" width="970" height="592" rx="14" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>')
svg.append(f'<text x="74" y="210" fill="#f1f5f9" font-size="17" font-weight="700" font-family="{FONT}">Decode Throughput by Concurrency (512-token cold sweeps, median tok/s)</text>')

pl, pr, pt, pb = 118, 992, 248, 706
pw, ph = pr - pl, pb - pt
max_tps = 190.0

for tick in [0, 40, 80, 120, 160]:
    y = pb - (tick / max_tps) * ph
    svg.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pr}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1.2"/>')
    svg.append(f'<text x="{pl - 12}" y="{y + 5:.1f}" text-anchor="end" fill="#94a3b8" font-size="13" font-family="{FONT}">{tick}</text>')

svg.append(f'<text x="72" y="{(pt + pb)/2:.1f}" transform="rotate(-90 72 {(pt + pb)/2:.1f})" text-anchor="middle" fill="#94a3b8" font-size="13.5" font-weight="600" font-family="{FONT}">Aggregate Decode (tok/s)</text>')

group_w = pw / len(CONCURRENCIES)
bar_gap = 7
inner_w = group_w - 36
bar_w = (inner_w - bar_gap * (len(SERIES) - 1)) / len(SERIES)

for gi, cname in enumerate(CONCURRENCIES):
    gx = pl + gi * group_w + 18
    for si, (label, color, vals, _) in enumerate(SERIES):
        v = vals[gi]
        bh = (v / max_tps) * ph
        bx = gx + si * (bar_w + bar_gap)
        by = pb - bh
        op = "1.0" if si in (2, 3, 4) else "0.84"
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{color}" fill-opacity="{op}"/>')
        fw = "700" if si == 4 else "500"
        tc = "#f8fafc" if si == 4 else "#cbd5e1"
        vstr = f"{v:.1f}" if si == 4 or v < 100 else f"{v:.0f}"
        svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 8:.1f}" text-anchor="middle" fill="{tc}" font-size="12" font-weight="{fw}" font-family="{FONT}">{vstr}</text>')
    svg.append(f'<text x="{gx + inner_w/2:.1f}" y="{pb + 32:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="15" font-weight="600" font-family="{FONT}">{cname}</text>')

# Right card: 32K Cold Prefill (x=1042..1552, w=510, y=174..766, h=592)
svg.append('<rect x="1042" y="174" width="510" height="592" rx="14" fill="#0f172a" stroke="#1e293b" stroke-width="1.2"/>')
svg.append(f'<text x="1068" y="210" fill="#f1f5f9" font-size="17" font-weight="700" font-family="{FONT}">32K Cold Prefill Speed</text>')
svg.append(f'<text x="1068" y="232" fill="#94a3b8" font-size="12.5" font-family="{FONT}">Zero cached tokens, 3 cold reps (+30.2% with 48 SMs)</text>')

rx, rw = 1068, 340
max_pf = 3100.0
for i, (label, color, _, pf) in enumerate(SERIES):
    ry = 276 + i * 88
    bw = (pf / max_pf) * rw
    fw = "700" if i == 4 else "500"
    tc = "#f8fafc" if i == 4 else "#cbd5e1"
    svg.append(f'<text x="{rx}" y="{ry}" fill="{tc}" font-size="13.5" font-weight="{fw}" font-family="{FONT}">{label}</text>')
    svg.append(f'<rect x="{rx}" y="{ry + 10}" width="{rw}" height="34" rx="5" fill="#1e293b"/>')
    svg.append(f'<rect x="{rx}" y="{ry + 10}" width="{bw:.1f}" height="34" rx="5" fill="{color}" fill-opacity="{"1.0" if i in (2,3,4) else "0.84"}"/>')
    svg.append(f'<text x="{rx + rw + 12}" y="{ry + 32}" fill="{tc}" font-size="13.5" font-weight="{"700" if i==4 else "600"}" font-family="{FONT}">{pf:,} tok/s</text>')

# Small clean callout box inside right card bottom
svg.append('<rect x="1068" y="704" width="458" height="42" rx="8" fill="#111c33" stroke="#1e3a5f" stroke-width="1"/>')
svg.append(f'<text x="1297" y="730" text-anchor="middle" fill="#cbd5e1" font-size="12.5" font-family="{FONT}">Clean restart p95 TTFT: 277 ms (1s) / 749 ms (8s) | 65.2 GiB / Spark</text>')

# Footer
svg.append('<line x1="48" y1="788" x2="1552" y2="788" stroke="#1e293b" stroke-width="1.2"/>')
svg.append(f'<text x="48" y="814" fill="#64748b" font-size="11.5" font-family="{FONT}">NemoChonk-Flash-422B | --lm-head-quantization bf12 --draft-head-quantization nvfp4 --no-context-parallel --no-gpu-kv-codec --gdp-quantization mxfp8</text>')
svg.append(f'<text x="1552" y="814" text-anchor="end" fill="#94a3b8" font-size="12.5" font-weight="600" font-family="{FONT}">github.com/cswenor/mistral5-flash-4x-dgx-spark-flare</text>')
svg.append('</svg>')

html = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>@page {{ size: {W}px {H}px; margin: 0; }} html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; }}</style></head>
<body>{"".join(svg)}</body></html>"""

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    html_p = td / "chart.html"
    pdf_p = td / "chart.pdf"
    html_p.write_text(html, encoding="utf-8")
    subprocess.run(["weasyprint", str(html_p), str(pdf_p)], check=True)
    subprocess.run(["pdftoppm", "-png", "-r", "144", "-singlefile", str(pdf_p), str(OUT_PNG.with_suffix(""))], check=True)

print("Rendered:", OUT_PNG, OUT_PNG.stat().st_size, "bytes")
