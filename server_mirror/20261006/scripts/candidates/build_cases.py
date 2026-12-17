"""Write cases.html: a few cases per candidate dataset for close reading.

Per dataset up to 4 faithful + 4 unfaithful (+1 undecided when the rule leaves some undecided), chosen in a
fixed hash order and spread over source-length bins; rows with source text are preferred. Each case shows
the converted gold, the original annotation fields, the summary and the full source (collapsed).
Reads converted.jsonl and stats.json from convert_candidates.py.
"""
import hashlib
import html
import json
import os
from collections import defaultdict
from pathlib import Path

HERE = Path(os.environ.get("CAND_OUT", Path(__file__).parent))
ORDER = ["<=512", "512-1K", "1-2K", "2-4K", "4-8K", ">8K", None]
SKIP = {"dataset", "subset", "id", "source", "summary", "faithful", "rule", "group", "src_tokens", "sum_tokens"}


def src_bin(t):
    if t is None:
        return None
    for edge, name in [(512, "<=512"), (1024, "512-1K"), (2048, "1-2K"), (4096, "2-4K"), (8192, "4-8K")]:
        if t <= edge:
            return name
    return ">8K"


def pick(rows, k):
    """k rows spread over source bins, fixed order by id hash."""
    by_bin = defaultdict(list)
    for r in sorted(rows, key=lambda r: hashlib.sha1(r["id"].encode()).hexdigest()):
        by_bin[src_bin(r.get("src_tokens"))].append(r)
    out = []
    while len(out) < k and any(by_bin.values()):
        for b in ORDER:
            if by_bin.get(b) and len(out) < k:
                out.append(by_bin[b].pop(0))
    return out


def esc(x):
    return html.escape(x if isinstance(x, str) else json.dumps(x, ensure_ascii=False))


def case_html(r):
    label = {True: ("faithful", "忠实"), False: ("unfaithful", "不忠实"), None: ("undecided", "规则无法判定")}[r["faithful"]]
    meta = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in r.items() if k not in SKIP and v not in (None, "", []))
    src = (f"<details><summary>原文（{r['src_tokens']:,} token，点开）</summary><pre>{esc(r['source'])}</pre></details>"
           if r.get("source") else "<p class='muted'>原文不在发布文件里，需要按 ID 恢复后才能看。</p>")
    return f"""<article class="case {label[0]}">
<header><span class="badge {label[0]}">{label[1]}</span> <code>{esc(r['id'])}</code>
<span class="muted">子集 {esc(r['subset'] or '—')} · 原文 {r.get('src_tokens', '?')} token · 摘要 {r['sum_tokens']} token</span></header>
<h4>摘要</h4><p class="summary">{esc(r['summary'])}</p>
<table class="meta">{meta}</table>{src}</article>"""


CATEGORIES = [
    ("v1 现有五个数据集", ["v1:RAGTruth-Summary", "v1:UniSumEval", "v1:DiverseSumm-LongFormFact", "v1:DiverSumm",
                          "v1:ScreenEval"]),
    ("人工标注（自然生成的摘要）", ["AggreFact", "Zhang23-LLMNews", "FaithBench", "VeriGray", "StorySumm", "TofuEval",
                          "SEAHORSE-en", "DiaSumFact", "Ramprasad24", "ExtEval", "Koh22-LongSum", "LongEval",
                          "Story-SumEval"]),
    ("人工打分量表（需要阈值）", ["DialSummEval", "LCFO"]),
    ("人工编辑 / 配对构造", ["SummEdits", "SummExecEdit", "FIB", "BUMP"]),
    ("合成、LLM 辅助或弱标签", ["HaluEval-Sum", "MSumBench-en", "LongSciVerify", "LongNovel"]),
    ("相邻任务：有据问答（不是摘要）", ["QA:RAGBench", "QA:HaluBench"]),
]


def main():
    stats = json.loads((HERE / "stats.json").read_text())
    rows = defaultdict(list)
    with open(HERE / "converted.jsonl") as f:
        for line in f:
            r = json.loads(line)
            rows[r["dataset"]].append(r)
    nav, body = [], []
    ordered = [(cat, ds) for cat, names in CATEGORIES for ds in names if ds in rows]
    ordered += [("其他", ds) for ds in rows if ds not in {d for _, d in ordered}]
    last_cat = None
    for cat, ds in ordered:
        rs = rows[ds]
        if cat != last_cat:
            body.append(f"<h1 class='cat'>{esc(cat)}</h1>")
            nav.append(f"<span class='muted'>｜{esc(cat)}：</span>")
            last_cat = cat
        st = stats[ds]
        with_src = [r for r in rs if r.get("source")] or rs
        chosen = pick([r for r in with_src if r["faithful"] is True], 4) + pick([r for r in with_src if r["faithful"] is False], 4)
        chosen += pick([r for r in with_src if r["faithful"] is None], 1)
        anchor = ds.replace(" ", "_")
        nav.append(f"<a href='#{anchor}'>{esc(ds)}</a>")
        bins = " · ".join(f"{b} {n}" for b, n in st["src_bins"].items() if n)
        body.append(f"""<section id="{anchor}"><h2>{esc(ds)}</h2>
<p><b>{st['rows']:,}</b> 条（忠实 {st['faithful']:,} / 不忠实 {st['unfaithful']:,} / 无法判定 {st['undecided']:,}），原文组 {st['groups']:,}。
原文长度：{esc(bins) or '原文待恢复'}</p><p class="muted">转换规则：{esc(rs[0]['rule'])}</p>
{''.join(case_html(r) for r in chosen)}</section>""")
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>候选数据集样例</title><style>
:root{{--bg:#fbfaf8;--fg:#1f1f1f;--muted:#6b6b6b;--card:#ffffff;--line:#e4e1dc;--ok:#1f7a4d;--bad:#b3261e;--mid:#8a6d00}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161616;--fg:#e8e6e3;--muted:#a09c96;--card:#202020;--line:#3a3836;--ok:#5cc28f;--bad:#f2897f;--mid:#e0c062}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"PingFang SC",sans-serif;margin:0 auto;max-width:980px;padding:16px}}
nav{{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:10px;font-size:13px}}
a{{color:inherit}} .muted{{color:var(--muted);font-size:13px}} h2{{margin-top:36px}} h1.cat{{margin-top:56px;font-size:22px;border-bottom:2px solid var(--line);padding-bottom:6px}}
.case{{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--line);border-radius:6px;padding:12px 14px;margin:14px 0}}
.case.faithful{{border-left-color:var(--ok)}} .case.unfaithful{{border-left-color:var(--bad)}} .case.undecided{{border-left-color:var(--mid)}}
.badge{{font-size:12px;padding:2px 8px;border-radius:10px;color:#fff}} .badge.faithful{{background:var(--ok)}} .badge.unfaithful{{background:var(--bad)}} .badge.undecided{{background:var(--mid)}}
.summary{{white-space:pre-wrap}} h4{{margin:10px 0 4px;font-size:13px;color:var(--muted)}}
table.meta{{font-size:12px;border-collapse:collapse;margin:6px 0;width:100%}} .meta th{{text-align:left;color:var(--muted);font-weight:normal;padding:2px 8px 2px 0;width:160px;vertical-align:top}}
.meta td{{word-break:break-word}} pre{{white-space:pre-wrap;max-height:420px;overflow:auto;font-size:13px;background:var(--bg);padding:10px;border-radius:4px}}
code{{font-size:12px}}</style></head><body>
<h1>数据集样例（2026-10-08，含 v1 与全部候选）</h1>
<p class="muted">每个数据集按固定顺序选 4 条忠实、4 条不忠实（规则留下无法判定的再加 1 条），尽量覆盖不同原文长度。标签是按各自转换规则换算后的整篇标签；表格里是原始标注字段。只用于阅读，不是评测结果。</p>
<nav>{''.join(nav)}</nav>{''.join(body)}</body></html>"""
    (HERE / "cases.html").write_text(page)
    print("cases.html", round(len(page) / 1e6, 1), "MB,", sum(1 for _ in body), "datasets")


if __name__ == "__main__":
    main()
