"""Draw accuracy differences against training size from a validated RARS table CSV.

    python scripts/plot_rars_joint.py results/report/tables.csv results/report/gaps.svg
"""

import argparse
from html import escape
import math
from pathlib import Path

import pandas as pd


# ---- Absolute gaps on common scales. A separate marker identifies the two-digit heads.
def _panel(data: pd.DataFrame, left: int, title: str) -> list[str]:
    def x(n: float) -> float:
        return left + 480 * (math.log10(n) - 2.4) / 2.7

    def y(delta: float) -> float:
        return 100 + 338 * (16 - delta) / 32

    marks = [f'<text class="suite" x="{left}" y="78">{title} · {len(data)}</text>']
    for gap in range(-15, 16, 5):
        line = "#506075" if gap == 0 else "#e0e6ed"
        marks.append(f'<path d="M{left} {y(gap)}h480" stroke="{line}"/>')
        marks.append(f'<text text-anchor="end" x="{left-9}" y="{y(gap)+4}">{gap}</text>')
    for tick, label in [(500, "500"), (2000, "2k"), (8000, "8k"), (32000, "32k"), (100000, "100k")]:
        marks.append(f'<text text-anchor="middle" x="{x(tick)}" y="459">{label}</text>')
    marks.append(f'<path d="M{x(16384)} 100v338" stroke="#96a4b2" stroke-dasharray="4 5"/>')
    marks.append(f'<text x="{x(16384)+5}" y="114">N ≥ 16,384</text>')
    for r in data.sort_values("c").itertuples():
        old = 100 * (r.ours_acc - r.full_acc)
        new = r.delta_pp
        color = "#176cbb" if r.c == 2 else "#049783" if r.c <= 10 else "#d34c32"
        loc = x(r.n)
        a, b = y(max(-16, min(16, old))), y(max(-16, min(16, new)))
        marks.append(f'<g><title>{escape(r.dataset)} | {old:+.2f} → {new:+.2f} pp</title>')
        marks.append(f'<path d="M{loc:.2f} {a:.2f}V{b:.2f}" stroke="#abb6c5" stroke-width="1.3"/>')
        marks.append(f'<circle cx="{loc:.2f}" cy="{a:.2f}" r="2.4" fill="#9daab9"/>')
        marks.append(f'<circle cx="{loc:.2f}" cy="{b:.2f}" r="3.8" fill="{color}" fill-opacity=".8"/></g>')
    return marks


def main() -> None:
    """Save an SVG with dataset names as native tooltips."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    df = pd.read_csv(args.source)
    old = 100 * (df.ours_acc - df.full_acc)
    if max(old.abs().max(), df.delta_pp.abs().max()) > 16:
        raise ValueError("Expand the common axis before rendering")
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 520">',
             '<rect width="1160" height="520" fill="#fff"/>',
             '<style>text{font:13px sans-serif;fill:#475569}.suite{font:bold 18px sans-serif;fill:#132e47}</style>',
             '<text class="suite" x="54" y="32">Accuracy relative to full TabICLv2 (pp)</text>']
    for pos, color, label in [(540, "#9daab9", "Previous RARS"), (700, "#176cbb", "New · binary"),
                              (850, "#049783", "New · 3–10"), (990, "#d34c32", "New · >10 classes")]:
        lines.append(f'<circle cx="{pos}" cy="27" r="4" fill="{color}"/><text x="{pos+10}" y="32">{label}</text>')
    lines.extend(_panel(df[df.suite == "tabarena"], 55, "TabArena"))
    lines.extend(_panel(df[df.suite == "talent"], 630, "TALENT"))
    lines.append('<text text-anchor="middle" x="580" y="497">Training rows per split (log scale)</text></svg>')
    args.dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
