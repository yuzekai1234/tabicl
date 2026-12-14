"""Static vector figures for publish_rars_regression.py, using measured reports.

Run via python scripts/publish_rars_regression.py --help on A800. These charts
are deterministic and need no browser, font download or graphics dependency.
"""

from __future__ import annotations

from html import escape
import math

import pandas as pd


# ---- Shared publication typography, primitives and series colours
INK, GREY, RULE = "#132c3b", "#495f6e", "#d7e0e4"
TEAL, AMBER, BLUE = "#006e64", "#b45119", "#315e9f"
WIDTH = 1120
SUITES = {"tabarena": "TabArena", "talent": "TALENT", "tune": "TALENT · 开发", "dev": "OpenML · 开发",
          "check": "TALENT · 确认"}
MODES = {"paper": "多视图", "single": "单视图"}
REFS = {"subset": "直接截断", "full": "Full", "localized": "Localized"}


def _text(
    x: float,
    y: float,
    value: str,
    size: int = 15,
    color: str = INK,
    align: str = "start",
    weight: int = 400,
) -> str:
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{align}" '
            f'fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')


def _line(x: float, y: float, xx: float, yy: float, stroke: str = RULE, width: float = 1.) -> str:
    return (f'<line x1="{x:.2f}" y1="{y:.2f}" x2="{xx:.2f}" y2="{yy:.2f}" '
            f'stroke="{stroke}" stroke-width="{width}"/>')


def _point(x: float, y: float, color: str, square: bool = False, radius: float = 5.) -> str:
    if square:
        return (f'<rect x="{x-radius:.2f}" y="{y-radius:.2f}" width="{radius*2:.2f}" '
                f'height="{radius*2:.2f}" fill="{color}"/>')
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="{color}"/>'


def _svg(title: str, subtitle: str, content: list[str], height: int) -> str:
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title info" xml:lang="zh-CN">',
        f'<title id="title">{escape(title)}</title><desc id="info">{escape(subtitle)}</desc>',
        '<style>text{font-family:Arial,"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;'
        'font-variant-numeric:tabular-nums}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        _text(30, 40, title, 24, weight=700),
        _text(30, 69, subtitle, 15, GREY),
    ]
    return "\n".join([*head, *content, "</svg>"]) + "\n"


def _step(value: float, target: int = 5) -> float:
    base = 10. ** math.floor(math.log10(max(value, .01) / target))
    return next(s for s in (base, 2 * base, 2.5 * base, 5 * base, 10 * base) if s * target >= value - 1e-12)


def _signed(value: float, decimals: int = 2) -> str:
    return f"{value:+.{decimals}f}".replace("-", "−")


# ---- Paired forest plot. Every row has a different, explicitly named reference.
def contrasts(summary: pd.DataFrame, paired: pd.DataFrame) -> str:
    """Plot signed effect sizes and 95% dataset intervals, with counts and cost ratios."""
    means = summary[summary.scope == "all"].set_index(["suite", "protocol", "method"])
    pairs = paired[(paired.scope == "all") & paired.vs.isin(REFS)]
    groups = [(s, p) for p in MODES for s in SUITES if (s, p, "ours") in means.index]
    rows = pairs.set_index(["suite", "protocol", "vs"])
    h = 127
    bottom = 129 + h * len(groups)
    left, right = 302., 686.
    low, high = min(0., pairs.signed_low.min()), max(0., pairs.signed_high.max())
    tick = _step(high - low)
    first = min(-1, math.floor(low / tick))
    last = max(1, math.ceil(high / tick))
    lo, hi = tick * first - .18 * tick, tick * last + .18 * tick

    def pos(value: float) -> float:
        return left + (right - left) * (value - lo) / (hi - lo)

    items = [
        _text(30, 108, "协议与套件", 14, GREY), _text(176, 108, "参照方法", 14, GREY),
        _text((left + right) / 2, 108, "RARS − 参照　负值表示 RARS 误差更低", 14, GREY, "middle"),
        _text(807, 108, "均值及 95% 区间（%）", 14, GREY, "middle"),
        _text(948, 108, "胜 / 平 / 负", 14, GREY, "middle"),
        _text(1092, 108, "计算量之比", 14, GREY, "end"),
    ]
    for i in range(first, last + 1):
        v = tick * i
        x = pos(v)
        items.append(_line(x, 129, x, bottom, GREY if i == 0 else RULE, 1.5 if i == 0 else 1.))
        items.append(_text(x, bottom + 22, f"{v:g}".replace("-", "−"), 13, GREY, "middle"))
    for i, (suite, protocol) in enumerate(groups):
        top = 129 + i * h
        base = means.loc[suite, protocol, "ours"]
        items.extend([_line(30, top, 1092, top),
                      _text(30, top + 45, SUITES[suite], 17, weight=700),
                      _text(30, top + 72, f"{MODES[protocol]} · {int(base.tables)} 张", 14, GREY)])
        for j, key in enumerate(REFS):
            row = rows.loc[suite, protocol, key]
            fraction = base.matrix_sum / means.loc[suite, protocol, key].matrix_sum
            y = top + 27 + j * 36
            color = BLUE if key == "full" else TEAL
            x1, x2 = pos(row.signed_low), pos(row.signed_high)
            label = f"{_signed(row.signed_pct)}  [{_signed(row.signed_low)}, {_signed(row.signed_high)}]"
            items.extend([
                _text(176, y + 5, REFS[key]), _line(x1, y, x2, y, color, 2.5),
                _line(x1, y - 4, x1, y + 4, color, 1.5), _line(x2, y - 4, x2, y + 4, color, 1.5),
                _point(pos(row.signed_pct), y, color, square=key == "full", radius=4.5),
                _text(807, y + 5, label, 14, INK, "middle"),
                _text(948, y + 5, f"{row.wins} / {row.ties} / {row.losses}", 14, INK, "middle"),
                _text(1092, y + 5, f"{100*fraction:.1f}%", 15, INK, "end", 600),
            ])
    items.extend([_line(30, bottom, 1092, bottom),
                  _text(30, bottom + 56, "误差差值按逐表较大的 RMSE 归一化。计算量之比为 RARS 的矩阵 FLOPs 总和除以该行参照方法的总和。", 14, GREY)])
    return _svg("保留 25% 训练行后，回归误差如何变化？",
                "每张表等权，先平均种子和划分。按数据集配对重采样 10,000 次。区间跨过零不能证明两种方法等效。",
                items, bottom + 78)


# ---- Performance at fixed row budgets
def frontier(summary: pd.DataFrame) -> str:
    """Show one point per measured single-view budget and suite."""
    labels = ["eighth", "main", "half"]
    data = summary[(summary.scope == "all") & (summary.protocol == "single")
                   & summary.method.isin(["ours", "subset"]) & summary.experiment.isin(labels)]
    top, bottom = 175, 397
    items = [
        _point(732, 37, TEAL), _text(745, 42, "RARS"),
        _point(836, 37, AMBER, True), _text(849, 42, "直接截断"),
        _point(970, 37, INK, radius=4), _text(982, 42, "Full"),
        _text(30, 98, "相对 Full 的平均落后量（%，越低越好）", 14, GREY),
    ]
    ymax = data.excess_pct.max()
    tick = _step(ymax)
    count = math.ceil(ymax / tick)
    floor = min(5., 75. * (1. - data.total_save_pct.max() / 100.))
    if floor <= 0 or count < 1:
        raise ValueError("Budget axes must be positive")

    def vert(y: float) -> float:
        return bottom - y / (tick * count) * (bottom - top)

    for i, suite in enumerate(("tabarena", "talent")):
        series = data[data.suite == suite].set_index(["experiment", "method"])
        left = 72. + i * 545.
        right = left + 452.

        def horiz(v: float) -> float:
            return left + (right - left) * math.log(v / floor) / math.log(110 / floor)

        items.append(_text(left, 133, SUITES[suite], 18, INK, weight=700))
        for t in range(count + 1):
            y = vert(t * tick)
            items.append(_line(left, y, right, y))
            items.append(_text(left - 10, y + 5, f"{t*tick:g}", 14, GREY, "end"))
        for v in (2., 5., 10., 20., 40., 100.):
            if v >= floor:
                x = horiz(v)
                items.extend([_line(x, bottom, x, bottom + 5, GREY),
                              _text(x, bottom + 24, f"{v:g}", 14, GREY, "middle")])
        for method, color, square in (("subset", AMBER, True), ("ours", TEAL, False)):
            points = []
            for run, name in zip(labels, ("12.5%", "25%", "50%"), strict=True):
                point = series.loc[run, method]
                x, y = horiz(100. - point.total_save_pct), vert(point.excess_pct)
                if method == "ours":
                    items.append(_text(x, 161, name, 14, GREY, "middle"))
                points.append((x, y))
            for a, b in zip(points, points[1:]):
                items.append(_line(*a, *b, color, 2.5))
            for x, y in points:
                items.append(_point(x, y, color, square, 5.5))
        items.append(_point(horiz(100.), bottom, INK, radius=4.5))
    items.append(_text(WIDTH / 2, 461, "占 Full 总矩阵 FLOPs 的比例（%，对数轴）", 15, GREY, "middle"))
    items.append(_text(30, 504, "图上方数字为训练行保留比例。各预算在自己的入选行上配对比较。超越 Full 的表记零，不抵销其他表的损失。", 14, GREY))
    return _svg("保留比例与计算量的关系", "单视图，按训练标签分层。纵轴只计逐表 RMSE 落后 Full 的部分。", items, 528)
