"""Minimal SVG chart writer (no matplotlib needed).

Charts are static images for the report; each data point carries an SVG <title>,
so hovering a point in a browser shows its exact value.
"""

from html import escape

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]   # validated categorical order
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FONT = "font-family='-apple-system, Helvetica, Arial, sans-serif'"


def _nice_ticks(lo, hi, n=5):
    if hi == lo:
        hi = lo + 1
    for step in (0.001, 0.002, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5,
                 1, 2, 5, 10, 20, 50, 100):
        if (hi - lo) / step <= n:
            break
    start = int(lo / step) * step
    if start > lo:
        start -= step
    ticks, t = [], start
    while t <= hi + step * 0.5:
        ticks.append(round(t, 6))
        t += step
    return ticks


def line_chart(path, title, series, x_label, y_label, y_range=None, marker_x=None,
               marker_label=None, w=640, h=380):
    """series: list of (name, [(x, y), ...])."""
    L, R, T, B = 64, 150, 48, 52
    pw, ph = w - L - R, h - T - B
    xs = [x for _, pts in series for x, _ in pts]
    ys = [y for _, pts in series for _, y in pts]
    x0, x1 = min(xs), max(xs)
    if y_range:
        y0, y1 = y_range
    else:
        pad = (max(ys) - min(ys)) * 0.08 or 0.05
        y0, y1 = min(ys) - pad, max(ys) + pad
    ticks = [t for t in _nice_ticks(y0, y1) if y0 - 1e-9 <= t <= y1 + 1e-9]
    sx = lambda x: L + (x - x0) / ((x1 - x0) or 1) * pw
    sy = lambda y: T + ph - (y - y0) / ((y1 - y0) or 1) * ph
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT}>",
           f"<rect width='{w}' height='{h}' fill='{SURFACE}'/>",
           f"<text x='{L}' y='26' font-size='15' font-weight='600' fill='{INK}'>{escape(title)}</text>"]
    for t in ticks:
        out.append(f"<line x1='{L}' x2='{L + pw}' y1='{sy(t):.1f}' y2='{sy(t):.1f}' stroke='{GRID}'/>")
        out.append(f"<text x='{L - 8}' y='{sy(t) + 4:.1f}' font-size='11' text-anchor='end' fill='{INK2}'>{t:g}</text>")
    integer_x = all(float(x).is_integer() for x in xs)
    xt = sorted(set(int(x) for x in xs)) if integer_x and x1 - x0 <= 25 else _nice_ticks(x0, x1)
    for t in xt:
        out.append(f"<text x='{sx(t):.1f}' y='{T + ph + 18}' font-size='11' text-anchor='middle' fill='{INK2}'>{t:g}</text>")
    out.append(f"<line x1='{L}' x2='{L + pw}' y1='{T + ph}' y2='{T + ph}' stroke='{INK2}'/>")
    out.append(f"<text x='{L + pw / 2}' y='{h - 12}' font-size='12' text-anchor='middle' fill='{INK2}'>{escape(x_label)}</text>")
    out.append(f"<text transform='translate(16 {T + ph / 2}) rotate(-90)' font-size='12' text-anchor='middle' fill='{INK2}'>{escape(y_label)}</text>")
    if marker_x is not None:
        out.append(f"<line x1='{sx(marker_x):.1f}' x2='{sx(marker_x):.1f}' y1='{T}' y2='{T + ph}' stroke='{INK2}' stroke-dasharray='4 4'/>")
        if marker_label:
            out.append(f"<text x='{sx(marker_x) + 6:.1f}' y='{T + 12}' font-size='11' fill='{INK2}'>{escape(marker_label)}</text>")
    for k, (name, pts) in enumerate(series):
        col = SERIES[k % len(SERIES)]
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2' stroke-linejoin='round'/>")
        if len(pts) <= 40:
            for x, y in pts:
                out.append(f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='4' fill='{col}' stroke='{SURFACE}' stroke-width='2'>"
                           f"<title>{escape(name)} | {x:g}: {y:.4f}</title></circle>")
        out.append(f"<text x='{L + pw + 12}' y='{T + 12 + k * 20}' font-size='12' fill='{INK}'>"
                   f"<tspan fill='{col}'>●</tspan> {escape(name)}</text>")
    out.append("</svg>")
    _write(path, out)


def confusion_svg(path, title, cm, labels=("negative", "positive"), w=420, h=380):
    L, T, cell = 130, 70, 120
    total = sum(map(sum, cm))
    peak = max(max(r) for r in cm)
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT}>",
           f"<rect width='{w}' height='{h}' fill='{SURFACE}'/>",
           f"<text x='20' y='28' font-size='15' font-weight='600' fill='{INK}'>{escape(title)}</text>",
           f"<text x='{L + cell}' y='{T - 22}' font-size='12' text-anchor='middle' fill='{INK2}'>Predicted</text>",
           f"<text transform='translate(28 {T + cell}) rotate(-90)' font-size='12' text-anchor='middle' fill='{INK2}'>True</text>"]
    for j, lab in enumerate(labels):
        out.append(f"<text x='{L + j * cell + cell / 2}' y='{T - 6}' font-size='12' text-anchor='middle' fill='{INK}'>{lab}</text>")
        out.append(f"<text x='{L - 8}' y='{T + j * cell + cell / 2 + 4}' font-size='12' text-anchor='end' fill='{INK}'>{lab}</text>")
    for i in range(2):
        for j in range(2):
            v = cm[i][j]
            a = 0.12 + 0.88 * v / peak
            txt = "#ffffff" if a > 0.55 else INK
            out.append(f"<rect x='{L + j * cell + 1}' y='{T + i * cell + 1}' width='{cell - 2}' height='{cell - 2}' rx='4' "
                       f"fill='{SERIES[0]}' fill-opacity='{a:.2f}'><title>true {labels[i]}, predicted {labels[j]}: {v}</title></rect>")
            out.append(f"<text x='{L + j * cell + cell / 2}' y='{T + i * cell + cell / 2}' font-size='20' font-weight='600' text-anchor='middle' fill='{txt}'>{v}</text>")
            out.append(f"<text x='{L + j * cell + cell / 2}' y='{T + i * cell + cell / 2 + 20}' font-size='11' text-anchor='middle' fill='{txt}'>{v / total:.1%}</text>")
    out.append("</svg>")
    _write(path, out)


def bar_chart(path, title, items, x_label, w=640, h=300):
    """Horizontal bars: items = [(label, value), ...] (values >= 0)."""
    L, R, T = 150, 70, 48
    bh, gap = 26, 8
    h = T + len(items) * (bh + gap) + 30
    peak = max(v for _, v in items) or 1
    pw = w - L - R
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT}>",
           f"<rect width='{w}' height='{h}' fill='{SURFACE}'/>",
           f"<text x='20' y='28' font-size='15' font-weight='600' fill='{INK}'>{escape(title)}</text>"]
    for k, (lab, v) in enumerate(items):
        y = T + k * (bh + gap)
        bw = max(2, v / peak * pw)
        out.append(f"<text x='{L - 8}' y='{y + bh / 2 + 4}' font-size='12' text-anchor='end' fill='{INK}'>{escape(lab)}</text>")
        out.append(f"<rect x='{L}' y='{y}' width='{bw:.1f}' height='{bh}' rx='4' fill='{SERIES[0]}'><title>{escape(lab)}: {v:g}</title></rect>")
        out.append(f"<text x='{L + bw + 6:.1f}' y='{y + bh / 2 + 4}' font-size='12' fill='{INK2}'>{v:,g}</text>")
    out.append(f"<text x='{L + pw / 2}' y='{h - 8}' font-size='12' text-anchor='middle' fill='{INK2}'>{escape(x_label)}</text>")
    out.append("</svg>")
    _write(path, out)


def _write(path, parts):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
