"""Create an offline, interactive report from audited scorecards.

On A800, from the repository root:
    python scripts/render_selective_report.py --report report_224 --out preview_247
    python scripts/render_selective_report.py --report report_230 --include_dev report_224 --out scorecard_247

Only aggregate table scores, never labels, predictions or data rows. Compute
all contrasts, including timing matches, once in report_selective_transfer.
Check all scope summaries against their rows before rendering the page.
"""

from __future__ import annotations

import argparse
import hashlib
from html import escape
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

import report_selective_transfer as report


RESULTS = Path("/data/yzk/tabicl/results/selective")
SCOPES = {
    "tabarena": "TabArena", "talent": "TALENT", "strict_source": "独立来源敏感性分析", "longdev": "开发集",
}
BANDS = {"long": "长表 · N ≥ 16,384", "medium": "中表 · N 为 8,193–16,383"}
PROFILES = {"1/4": "25%", "1/8": "12.5%", "1/2": "50%"}
CONTROLS = (
    ("subset", "仅用完全相同的 K 行"), ("global", "全表编码后取 K 行"), ("delta", "旧差分读取器"),
    ("count", "仅作类别先验修正"), ("late", "关掉写回，保留末端混合"), ("wrongdual", "打乱未选标签后重拟合（含末端）"),
    ("mismatchdual", "打乱 K 行写回位置"), ("suppdual", "仅支持侧写回"), ("querydual", "仅查询侧写回"),
    ("baredual", "去掉附加列组"), ("shift", "保留写回，移除末端混合"),
    ("shallow", "仅浅层读数"), ("fullblend", "全量深层加同一末端读数"),
)


# ---- All statistics are precomputed, including group weighting and time comparability
def _check(rows: pd.DataFrame, s: pd.Series) -> None:
    required = ["n", "q", "k", "d_auc", "d_logloss", "log_speed_full", "d_auc_vs_late"]
    if (rows.empty or not np.isfinite(rows[required]).all().all() or not rows.summaries.eq(0).all()
            or not np.allclose(rows.updates, 12 * rows.k) or not np.allclose(rows.query_updates, 12 * rows.q)
            or rows.dataset.duplicated().any() or len(rows) != s.units):
        raise ValueError("Missing observations or invalid ICL ledger")
    expected = {
        "d_auc": rows.d_auc.mean(), "d_logloss": rows.d_logloss.mean(),
        "speed_full": np.exp(rows.log_speed_full.mean()), "worst": rows.d_auc.min(),
        "losses_05": (rows.d_auc < -.5).sum(), "slower": (rows.log_speed_full < 0.).sum(),
        "within_10pct_units": rows.within_10pct_matched.sum(),
        "within_10pct_d_auc": rows.within_10pct_d_auc.mean(),
    }
    for field, _ in CONTROLS:
        for metric in ("d_auc", "d_logloss"):
            name = metric + "_vs_" + field
            expected[name] = rows[name].mean()
    for key, value in expected.items():
        if not np.isclose(s.get(key, np.nan), value, rtol=1e-9, atol=1e-9, equal_nan=True):
            raise ValueError(f"Summary disagrees with table data for {key}")


def _panels(path: Path) -> list[tuple]:
    summary = pd.read_csv(path / "summary.csv")
    tables = pd.read_csv(path / "tables.csv")
    if (not tables.seeds.eq(5).all() or set(tables.profile) != set(PROFILES)
            or tables.duplicated(["suite", "band", "profile", "dataset"]).any()
            or not pd.api.types.is_bool_dtype(tables.strict_source)):
        raise ValueError("Expected one five-seed estimate per table and budget")
    keys = ["band", "scope", "profile"]
    source = set(tables.suite) == {"tabarena", "talent"}
    if not source and set(tables.suite) != {"longdev"}:
        raise ValueError("Do not pool development and independent data")
    groups = list(SCOPES)[:3] if source else ["longdev"]
    expected = [(b, g, p) for b in (BANDS if source else ["long"]) for g in groups for p in PROFILES]
    if len(summary) != len(expected) or set(zip(*(summary[k] for k in keys))) != set(expected):
        raise ValueError("Incomplete scorecard")
    panels = []
    for band, scope, profile in expected:
        unit = summary[(summary.band == band) & (summary.scope == scope) & (summary.profile == profile)].iloc[0]
        group = tables[(tables.band == band) & (tables.profile == profile)]
        family = scope == "strict_source"
        rows = report._reduce(group if family else group[group.suite == scope], family)
        _check(rows, unit)
        panels.append((unit, rows.sort_values("d_auc").reset_index(drop=True)))
    return panels


# ---- Small SVG with data-derived range, exact table key and no external assets
def _number(x: float, places: int = 3, sign: bool = True) -> str:
    if x is None or not math.isfinite(x):
        return "—"
    return f"{x:+.{places}f}" if sign else f"{x:,.{places}f}"


def _interval(s: pd.Series, key: str, places: int = 3) -> str:
    return " – ".join(_number(s.get(key + "_" + t), places, False) for t in ("lo", "hi"))


def _color(value: float) -> str:
    return "positive" if value >= 0. else "negative"


def _plot(rows: pd.DataFrame, panel: str) -> str:
    points = [(r.log_speed_full / math.log(2.), r.d_auc) for r in rows.itertuples()]
    low = math.floor(min([-.3] + [i for i, _ in points]) * 2.) / 2.
    high = math.ceil(max([.3] + [i for i, _ in points]) * 2.) / 2.
    base = min([-.25] + [j for _, j in points])
    top = max([.1] + [j for _, j in points])
    step = next(t for t in (.1, .2, .5, 1, 2, 5, 10, 20, 50, 100) if (top - base) / t <= 6.)
    left, right = math.floor(base / step), math.ceil(top / step)

    def x(value: float) -> float:
        return 83. + (value - low) * 717. / (high - low)

    def y(value: float) -> float:
        return 278. - (value / step - left) * 237. / (right - left)

    svg = ['<svg viewBox="0 0 840 352" role="group" aria-label="速度比与 AUC 差值散点图">',
           '<text x="12" y="19">ΔAUC（百分点）</text>',
           '<text x="442" y="340" text-anchor="middle">全量耗时 ÷ 本方法耗时（对数刻度）</text>']
    for i in range(math.ceil(low), math.floor(high) + 1):
        px = x(i)
        svg.append(f'<path class="{"zero" if i == 0 else "grid"}" d="M{px} 32V290"/>'
                   f'<text x="{px}" y="312" text-anchor="middle">{2. ** i:g}×</text>')
    for i in range(left, right + 1):
        py = y(i * step)
        svg.append(f'<path class="{"zero" if i == 0 else "grid"}" d="M73 {py}H810"/>'
                   f'<text x="65" y="{py + 5}" text-anchor="end">{i * step:.1f}</text>')
    for idx, (v, score) in enumerate(points):
        row = rows.iloc[idx]
        tip = f"{row.dataset} · {math.exp(row.log_speed_full):.2f}× · {_number(score)} 点"
        svg.append(f'<a href="#{panel}-r{idx}" class="{_color(score)}" aria-label="{escape(tip)}">'
                   f'<title>{escape(tip)}</title><circle cx="{x(v)}" cy="{y(score)}" r="7.5"/></a>')
    return "".join(svg) + "</svg>"


def _table(rows: pd.DataFrame, key: str) -> str:
    header = ("任务或来源", "N", "K", "Q", "ΔAUC", "ΔLL", "速度比", "首次 ms", "全量 ms",
              "写回 ΔAUC", "同时间 ΔAUC", "种子 σ", "对同 K 行", "对全表编码", "对差分读取")
    body = []
    for idx, row in rows.iterrows():
        speed = math.exp(row.log_speed_full)
        body.append(
            f'<tr id="{key}-r{idx}"><th scope="row">{escape(row.dataset)}</th>'
            f'<td>{row.n:,.0f}</td><td>{row.k:,.0f}</td><td>{row.q:,.0f}</td>'
            f'<td class="{_color(row.d_auc)}">{_number(row.d_auc)}</td><td>{_number(row.d_logloss, 4)}</td>'
            f'<td class="{_color(speed - 1)}">{speed:.2f}×</td>'
            f'<td>{row.cold_ms:,.0f}</td><td>{row.full_cold_ms:,.0f}</td>'
            f'<td>{_number(row.d_auc_vs_late)}</td><td>{_number(row.within_10pct_d_auc)}</td>'
            f'<td>{row.seed_sd:.3f}</td><td>{_number(row.d_auc_vs_subset)}</td>'
            f'<td>{_number(row.d_auc_vs_global)}</td><td>{_number(row.d_auc_vs_delta)}</td></tr>'
        )
    titles = "".join(f'<th scope="col">{h}</th>' for h in header)
    return f'<div class="scroll"><table><thead><tr>{titles}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'



# ---- Text alternatives for point estimates, timing definitions and uncertainty
def _contrasts(s: pd.Series) -> str:
    items = []
    for name, label in CONTROLS:
        auc = "d_auc_vs_" + name
        loss = "d_logloss_vs_" + name
        accent = ' class="focus"' if name in ("late", "fullblend") else ""
        items.append(f'<tr{accent}><th scope="row">{label}</th>'
                     f'<td>{_number(s[auc])}</td><td>{_interval(s, auc)}</td>'
                     f'<td>{_number(s[loss], 4)}</td><td>{_interval(s, loss, 4)}</td></tr>')
    return (
        '<div class="scroll"><table><thead><tr><th>参照</th><th>ΔAUC</th><th>95% 区间</th>'
        '<th>ΔLL</th><th>95% 区间</th></tr></thead><tbody>' + "".join(items) + '</tbody></table></div>'
    )


def _times(s: pd.Series) -> str:
    items = []
    for key, label in (("within_10pct", "耗时相差不超过 10%"), ("affordable", "不超时的最大上下文"),
                       ("same_slots", "相同深层行数")):
        units = int(s[key + "_units"])
        slots = f"{s[key + '_reference_slots']:.1%}" if units else "—"
        speed = f"{s[key + '_speed']:.2f}×" if units else "—"
        items.append(f'<tr><th scope="row">{label}</th><td>{units} / {s.units}</td><td>{slots}</td>'
                     f'<td>{speed}</td><td>{_number(s.get(key + "_d_auc"))}</td>'
                     f'<td>{_number(s.get(key + "_d_logloss"), 4)}</td></tr>')
    return (
        '<div class="scroll"><table><thead><tr><th>对照条件</th><th>有可比结果</th><th>对照 K/N</th>'
        '<th>速度比</th><th>ΔAUC</th><th>ΔLL</th></tr></thead><tbody>' + "".join(items) + '</tbody></table></div>'
    )


def _panel(s: pd.Series, rows: pd.DataFrame, key: str, initial: bool) -> str:
    family = s.scope == "strict_source"
    unit = "个来源" if family else "张表"
    scope = SCOPES[s.scope]
    caption = f"{scope} · {BANDS[s.band]} · {PROFILES[s.profile]} 支持预算"
    controls = [
        ("平均 ΔAUC", _number(s.d_auc), f"百分点　{_interval(s, 'd_auc')}"),
        ("平均 Δlog loss", _number(s.d_logloss, 4), f"自然单位　{_interval(s, 'd_logloss', 4)}"),
        ("端到端速度比", f"{s.speed_full:.2f}×", f"几何平均　{_interval(s, 'speed_full', 2)}"),
        ("加速且 ΔAUC ≥ −0.2", f"{s.joint} / {s.units}", f"慢于全量的有 {s.slower} {unit}"),
    ]
    cards = "".join(
        f"<div><span>{name}</span><strong>{value}</strong><small>{note}</small></div>"
        for name, value, note in controls
    )
    desc = (
        "按预设清单排除已知相关来源，各来源内先平均，再按来源等权。单行可能包含多张表。"
        if family else "套件内先平均同一张表的折，再按表等权。"
    )
    if s.scope == "longdev":
        desc = "模型设计期间已使用这些表。这里的改进可能偏乐观。"
    hidden = "" if initial else " hidden"
    tail = _number(s.d_tail_logloss, 4)
    return f"""
<section id="{key}" data-band="{s.band}" data-scope="{s.scope}" data-budget="{s.profile}"{hidden}>
<h2>{caption}</h2><p>{s.units} {unit}。{desc}主参照为同精度、同预处理的优化全量单视图。</p>
<div class="cards">{cards}</div>
<div class="grid2">
<div class="figure"><h3>每个点对应一{unit}</h3>
{_plot(rows, key)}
<p>越靠右越快，越靠上 AUC 越好。选择圆点定位明细。横线代表精度持平，竖线代表同等耗时。</p></div>
<aside><h3>平均值之外</h3>
<p>AUC 提高的有 {s.wins} {unit}，中位变化 {_number(s["median"])} 点。
最差的 {escape(s.worst_task)} 为 {_number(s.worst)} 点。去掉 ΔAUC 最高的两项后，平均 {_number(s.all_but_two)} 点。</p>
<p>损失超过 0.1、0.2、0.5、1 点的分别有 {s.losses_01}、{s.losses_02}、{s.losses_05}、{s.losses_1} 项。
各表选行种子的平均标准差 {s.seed_sd:.3f} 点。低频类 ΔLL 为 {tail}，共 {s.tail_units} 项。</p>
<h3>一次深层调用</h3>
<p>支持状态占全量 {s.slots:.1%}，计入查询后全部状态占 {s.single_states:.1%}。
支持自注意力和查询读取的交互对合计占 {s.single_pairs:.1%}。全表浅层检索、编码和权重加载均计入时间。</p>
</aside></div>
<h3>逐项结果，按 AUC 变化从低到高</h3>
<p>写回列与关掉写回但保留附加列和同一末端读数的方案相比。同时间列只用计时种子。横杠表示无完整匹配。
N、K、Q 为支持、入选、查询行数的均值，表内四舍五入。右侧最后三列均为 AUC 差值，固定相同的 K 行及其顺序。</p>
{_table(rows, key)}
<h3>两种全量参照</h3>
<p>相对优化全量，平均 AUC 为 {s.auc:.5f} 对 {s.ref_auc:.5f}，log loss 为 {s.logloss:.5f} 对 {s.ref_logloss:.5f}，
首次平均耗时 {s.cold_ms:,.0f} 对 {s.full_cold_ms:,.0f} 毫秒，增量峰值显存 {s.peak_mib:,.0f} 对 {s.full_peak_mib:,.0f} MiB。
相对官方默认单视图，ΔAUC {_number(s.d_auc_stock)} 点，ΔLL {_number(s.d_logloss_stock, 4)}，速度比 {s.speed_stock:.2f}×。</p>
<h3>在相同推理时间内能处理多少随机样本</h3>
<p>只根据耗时在普通分层抽取与全量中匹配。普通分层抽取没有主方法的少数类最低配额，可能选中不同样本。
任何一折未匹配时，整张表不计入相应分数差。两边都用种子 17。
速度比等于该行匹配对照的耗时除以本方法耗时。</p>
{_times(s)}
<h3>未选行的贡献</h3>
<p>每一行均为本方法减去指定参照。涉及 K 的比较固定有序样本。
末端混合使用 75% 深层与 25% 浅层 logits。全量加同一末端读数只在输出侧增强，输入增强全量另行分析。</p>
{_contrasts(s)}
</section>"""


# ---- No network, user HTML, third-party JavaScript, libraries or remote fonts
STYLE = """
*{box-sizing:border-box}body{margin:0;color:#132f3a;background:#f7f8f4;font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1300px;padding:42px 4vw 55px;margin:auto}h1,h2,h3,p{margin:0 0 12px}
h1{font-size:clamp(27px,3.6vw,49px);line-height:1.2;letter-spacing:-1px}h2{font-size:22px;margin-top:22px}
h3{font-size:17px;margin-top:26px}p,small{color:#47606a}header p{max-width:840px;font-size:16px}
header span{color:#086e66;font-weight:bold;font-size:13px;letter-spacing:1px}
nav{display:flex;flex-wrap:wrap;gap:14px;margin-top:24px;padding:15px 0;border-block:1px solid #b6c9c6}
label{font-size:13px;font-weight:bold}select{margin-left:9px;padding:8px;border:1px solid #a1baba;border-radius:6px;
font:inherit;font-size:15px;color:inherit;background:white;max-width:100%}select:focus{outline:3px solid #72c8b9}
.cards,.grid2{display:grid;gap:14px;margin:24px 0}.cards{grid-template-columns:repeat(auto-fit,minmax(208px,1fr))}
.cards div,.figure,aside{background:white;padding:18px;border:1px solid #dce3df;border-radius:12px}
.cards strong{font-size:30px;display:block;line-height:1.4;font-variant-numeric:tabular-nums}.cards span{font-size:14px}
.grid2{grid-template-columns:2fr 1fr}.grid2 h3:first-child{margin-top:0}.figure p{font-size:13px}
svg{display:block;width:100%;height:auto}svg text{fill:#43626a;font-size:16px}
.grid{stroke:#d7e2e3}.zero{stroke:#51727b;stroke-width:1.5;stroke-dasharray:5 3}
.positive{color:#007569}.negative{color:#ab422d}circle{fill:currentColor;fill-opacity:.84;stroke:white;stroke-width:1.4}
a:focus circle,a:hover circle{stroke:#162b3c;stroke-width:3}
.scroll{overflow:auto;background:white;border:1px solid #dce3df;border-radius:8px}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #e4ecea;padding:9px 11px}
th:first-child{text-align:left;position:sticky;left:0;background:inherit;max-width:min(33vw,320px);white-space:normal;overflow-wrap:anywhere}
thead tr{background:#173b49;color:white}tbody tr{background:#fff}tbody tr:nth-child(even){background:#f3f7f6}
tbody tr:target,tbody tr:hover{background:#ffefc7}tbody tr.focus{background:#d9ede8}
footer{border-top:1px solid #c4d4d1;padding-top:18px;margin-top:35px;font-size:13px}
[hidden]{display:none!important}@media(max-width:780px){.grid2{grid-template-columns:1fr}main{padding:26px 16px}
.cards{gap:8px;grid-template-columns:repeat(2,minmax(0,1fr))}.cards div{padding:11px}.cards strong{font-size:23px}}
@media print{body{background:#fff}nav{display:none}main{padding:0}.scroll{overflow:visible}table{font-size:9px}
td,th{padding:4px 2px}h3{break-after:avoid}tr,.figure,.cards{break-inside:avoid}}
"""

BROWSER = """
const scopes=document.querySelector('#scope'), bands=document.querySelector('#band'), budgets=document.querySelector('#budget');
const sections=[...document.querySelectorAll('section')];
function choose(event){
  // A queued hashchange can arrive after a user selects another panel.
  // Remove the old row destination before the next change can restore it.
  if(event && location.hash)history.replaceState(null, '', location.href.split('#')[0]);
  for(const opt of bands.options)
    opt.disabled=!sections.some(x=>x.dataset.scope===scopes.value && x.dataset.band===opt.value);
  if(!bands.selectedOptions.length || bands.selectedOptions[0].disabled)bands.value='long';
  for(const panel of sections)
    panel.hidden=!(panel.dataset.scope===scopes.value && panel.dataset.band===bands.value && panel.dataset.budget===budgets.value);
}
for(const field of [scopes,bands,budgets])field.addEventListener('change',choose);
function locate(){
  const tr=document.getElementById(location.hash.slice(1));
  if(!tr || tr.tagName!=='TR')return;
  const panel=tr.closest('section');
  scopes.value=panel.dataset.scope;
  bands.value=panel.dataset.band;
  budgets.value=panel.dataset.budget;
  choose();
  tr.scrollIntoView({block:'center'});
}
choose();locate();window.addEventListener('hashchange',locate);
"""


def _page(panels: list[tuple], stamp: str) -> str:
    def options(field: str, labels: dict) -> str:
        available = set(s[field] for s, _ in panels)
        return "".join(f'<option value="{k}">{v}</option>' for k, v in labels.items() if k in available)

    blocks = "".join(_panel(s, frame, f"p{i}", i == 0) for i, (s, frame) in enumerate(panels))
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Read All, Reason Selectively · 单视图评测</title><style>{STYLE}</style></head><body><main>
<header><span>TabICLv2　/　首轮单视图分类实验　/　A800</span>
<h1>Read All, Reason Selectively</h1>
<p>所有训练行参与浅层读取。每层只更新 K 个真实支持状态和 Q 个查询，不增加摘要或探针。
AUC 差值以百分点计，越高越好。log loss 差值简称 ΔLL，越低越好。速度比大于 1 才有加速。</p></header>
<nav aria-label="选择评测范围">
<label>数据<select id="scope">{options("scope", SCOPES)}</select></label>
<label>支持行数<select id="band">{options("band", BANDS)}</select></label>
<label>深层预算<select id="budget">{options("profile", PROFILES)}</select></label></nav>
<noscript>当前显示第一组结果。可在浏览器中启用 JavaScript 切换其余组。</noscript>
<div aria-live="polite">{blocks}</div>
<footer><p>五个选行种子按同一划分配对，区间为按表或来源有放回抽样 20,000 次得到的 95% 分位区间。
0.2 点仅用于描述分布。长表与中表均为 2–10 类原生分类任务。低频类别在训练支持中的比例小于 5%。
计时使用同卡 AMP，禁用 FA3，预热后交错重复三次取中位数，包含 fit 和首次 predict_proba。
全量与本方法均无权重常驻、无 KV 缓存。速度比先取对数再跨表平均，可能与两列平均耗时之比不同。</p>
<p>{escape(stamp)}</p></footer></main><script>{BROWSER}</script></body></html>"""


def main() -> None:
    """Create a new self-contained document alongside a checksummed manifest."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True)
    p.add_argument("--include_dev")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    names = [args.report] + ([args.include_dev] if args.include_dev else [])
    if len(set(names + [args.out])) != len(names) + 1 or any(
        not re.fullmatch("[a-zA-Z0-9_-]+", name) for name in names + [args.out]
    ):
        p.error("Expected unique run names")
    panels, hashes = [], {}
    for index, name in enumerate(names):
        path = RESULTS / name
        parts = _panels(path)
        if len(names) == 2 and (parts[0][0].scope == "longdev") != bool(index):
            p.error("Add the development panel only as the second run")
        panels.extend(parts)
        for item in ("summary.csv", "tables.csv", "audit.csv", "config.json"):
            hashes[f"{name}/{item}"] = hashlib.sha256((path / item).read_bytes()).hexdigest()
    stamp = "　·　".join(names) + f"　/　{len(panels)} 组完整统计，含逐项配对结果。"
    page = _page(panels, stamp)
    out = RESULTS / args.out
    out.mkdir(exist_ok=False)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("Checked", len(panels), "panels", len(page.encode()), "bytes")


if __name__ == "__main__":
    main()
