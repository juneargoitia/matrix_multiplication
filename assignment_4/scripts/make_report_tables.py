"""Builds the LaTeX tables of the report from the CSV files (nothing is typed by hand).

    python scripts/make_report_tables.py
    python scripts/make_report_tables.py --summary results/tables/benchmark_summary.csv \
        --raw results/tables/benchmark_raw.csv --a3 ../assignment_3/results/summary.csv --out report/tables

Inputs : Assignment 4 summary + raw CSV (scripts/summarize_results.py), Assignment 3 summary CSV.
Outputs: report/tables/*.tex (included by report/main.tex) and report/tables/key_numbers.json (every number quoted in the text).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPARK, NUMPY, LOCAL = "spark_block_int64", "numpy_int64_seq", "local_block_int64"


def fmt(x: float, sig: int = 3) -> str:
    """Number with `sig` significant digits, no scientific notation."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if x == 0:
        return "0"
    digits = max(0, sig - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{digits}f}"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=PROJECT_ROOT / "results/tables/benchmark_summary.csv")
    ap.add_argument("--raw", type=Path, default=PROJECT_ROOT / "results/tables/benchmark_raw.csv")
    ap.add_argument("--a3", type=Path, default=PROJECT_ROOT.parent / "assignment_3/results/summary.csv")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "report/tables")
    args = ap.parse_args()

    s = pd.read_csv(args.summary)
    raw = pd.read_csv(args.raw)
    a3 = pd.read_csv(args.a3)
    sizes = sorted(s["n"].unique())
    key: dict = {}

    def sp(n, b, k):
        r = s[(s.method == SPARK) & (s.n == n) & (s.block_size == b) & (s.workers == k)]
        return r.iloc[0]

    def blocks4(n):  # b = ceil(n/4)
        return math.ceil(n / 4)

    # ---------------------------------------------------------------- table 1: common sizes, all methods
    def a3row(build, variant, p, n):
        r = a3[(a3.Size == n) & (a3.Build == build) & (a3.Variant == variant) & (a3.RequestedThreads == p)]
        return r.iloc[0]

    rows = []
    def add(label, getter):
        cells = []
        for n in sizes:
            m, q = getter(n)
            cells += [fmt(m), fmt(q)]
        rows.append((label, cells))

    add(r"A3 C, sequential \texttt{ikj} (float64)", lambda n: (a3row("seq", "ikj", 1, n).MedianTime, a3row("seq", "ikj", 1, n).IQRTime))
    add(r"A3 C, sequential tiled $b{=}64$ (float64)", lambda n: (a3row("seq", "tile", 1, n).MedianTime, a3row("seq", "tile", 1, n).IQRTime))
    add(r"A3 OpenMP \texttt{ikj}, $p{=}4$ (float64)", lambda n: (a3row("omp", "ikj", 4, n).MedianTime, a3row("omp", "ikj", 4, n).IQRTime))
    add(r"A3 OpenMP tiled, $p{=}4$ (float64)", lambda n: (a3row("omp", "tile", 4, n).MedianTime, a3row("omp", "tile", 4, n).IQRTime))
    add(r"A4 NumPy \texttt{a @ b}, 1 thread (int64)", lambda n: tuple(s[(s.method == NUMPY) & (s.n == n)][["action_median_s", "action_iqr_s"]].iloc[0]))
    add(r"A4 blocked NumPy, 1 process, $4{\times}4$ blocks (int64)", lambda n: tuple(s[(s.method == LOCAL) & (s.n == n) & (s.block_size == blocks4(n))][["action_median_s", "action_iqr_s"]].iloc[0]))
    for k in (1, 2, 4):
        add(rf"A4 Spark \texttt{{local[{k}]}}, $4{{\times}}4$ blocks (int64)", lambda n, k=k: (sp(n, blocks4(n), k).action_median_s, sp(n, blocks4(n), k).action_iqr_s))

    head = " & ".join([r"\multicolumn{2}{c}{$n=%d$}" % n for n in sizes])
    sub = " & ".join(["median & IQR"] * len(sizes))
    cm = " ".join([rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(sizes))])
    body = "\n".join(f"{lab} & " + " & ".join(c) + r" \\" for lab, c in rows)
    tex = (r"\begin{tabular}{l" + "rr" * len(sizes) + "}\n\\toprule\nMethod & " + head + " \\\\\n" + cm + "\n & " + sub +
           " \\\\\n\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}\n")
    write(args.out / "tab_common_sizes.tex", tex)

    # ---------------------------------------------------------------- table 2: Spark strong scaling
    sparkdf = s[s.method == SPARK].sort_values(["n", "blocks_per_dim", "workers"])
    lines = []
    prev = None
    for _, r in sparkdf.iterrows():
        grp = (int(r.n), int(r.block_size))
        lead = ""
        if grp != prev:
            if prev is not None:
                lines.append(r"\midrule")
            lead = f"{int(r.n)} & {int(r.blocks_per_dim)}$\\times${int(r.blocks_per_dim)} ($b{{=}}{int(r.block_size)}$)"
        else:
            lead = " & "
        prev = grp
        lines.append(
            f"{lead} & {int(r.workers)} & {fmt(r.action_median_s)} & {fmt(r.action_iqr_s)} & {fmt(r.speedup_vs_w1, 2)} & "
            f"{fmt(r.efficiency_vs_w1, 2)} & {fmt(r.task_bound_speedup, 2)} & {fmt(r.rss_median_mb, 3)} & "
            f"{fmt(r.shuffle_write_mb_median, 3)} & {fmt(r.est_shuffle_mb, 3)} \\\\")
    tex = (r"\begin{tabular}{rlrrrrrrrrr}" + "\n\\toprule\n"
           r"$n$ & blocks & $k$ & $T_k$ (s) & IQR (s) & $S_k$ & $E_k$ & bound & RSS (MB) & shuffle (MB) & est. (MB) \\" + "\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(args.out / "tab_spark_scaling.tex", tex)

    # ---------------------------------------------------------------- table 3: fixed cost per worker slot at n = 400
    n0 = min(sizes)
    lines = []
    for k in (1, 2, 4):
        cells = []
        for ratio in (4, 12):
            b = math.ceil(n0 / ratio)
            r = sp(n0, b, k)
            cells += [fmt(r.action_median_s), fmt(r.action_median_s / k)]
        lines.append(f"{k} & " + " & ".join(cells) + r" \\")
    loc = [s[(s.method == LOCAL) & (s.n == n0) & (s.block_size == math.ceil(n0 / r))].action_median_s.iloc[0] for r in (4, 12)]
    tex = (r"\begin{tabular}{rrrrr}" + "\n\\toprule\n"
           rf" & \multicolumn{{2}}{{c}}{{$4{{\times}}4$ blocks ($b={math.ceil(n0/4)}$)}} & \multicolumn{{2}}{{c}}{{$12{{\times}}12$ blocks ($b={math.ceil(n0/12)}$)}} \\" + "\n"
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" + "\n"
           r"$k$ & $T_k$ (s) & $T_k/k$ (s) & $T_k$ (s) & $T_k/k$ (s) \\" + "\n\\midrule\n" + "\n".join(lines) +
           "\n\\midrule\n"
           rf"\multicolumn{{5}}{{l}}{{Blocked NumPy, 1 process: {fmt(loc[0])} s ($b={math.ceil(n0/4)}$), {fmt(loc[1])} s ($b={math.ceil(n0/12)}$)}} \\" + "\n"
           "\\bottomrule\n\\end{tabular}\n")
    write(args.out / "tab_fixed_cost.tex", tex)

    # ---------------------------------------------------------------- table 4: memory
    lines = []
    for n in sizes:
        b = blocks4(n)
        g = lambda m, **kw: s[(s.method == m) & (s.n == n) & ((s.block_size == kw.get("b", s.block_size)) if True else True) & ((s.workers == kw.get("k", s.workers)))].rss_median_mb.iloc[0]
        lines.append(
            f"{n} & {fmt(g(NUMPY))} & {fmt(g(LOCAL, b=b))} & {fmt(g(SPARK, b=b, k=1))} & {fmt(g(SPARK, b=b, k=2))} & {fmt(g(SPARK, b=b, k=4))} & {fmt(3 * 8 * n * n / 2**20)} \\\\")
    tex = (r"\begin{tabular}{rrrrrrr}" + "\n\\toprule\n"
           r"$n$ & NumPy & blocked NumPy & Spark $k{=}1$ & Spark $k{=}2$ & Spark $k{=}4$ & $3\cdot 8n^2$ \\" + "\n\\midrule\n"
           + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write(args.out / "tab_memory.tex", tex)

    # ---------------------------------------------------------------- key numbers quoted in the text
    ok = raw[raw.status == "ok"]
    key["n_rows"] = int(len(raw))
    key["n_ok"] = int(len(ok))
    key["by_method"] = {k: int(v) for k, v in raw.groupby("method").size().items()}
    key["all_verified_true"] = bool((raw.verified_exact.astype(str).str.lower() == "true").all())
    key["all_a3_true"] = bool((raw.matches_a3_checksum.astype(str).str.lower() == "true").all())
    key["verification_modes"] = {k: int(v) for k, v in raw.groupby("verification_mode").size().items()}
    sp_ok = ok[ok.method == SPARK]
    key["setup_median_s"] = float(sp_ok.setup_s.median())
    key["setup_min_s"] = float(sp_ok.setup_s.min())
    key["setup_max_s"] = float(sp_ok.setup_s.max())
    key["campaign_hours"] = float(raw.elapsed_since_campaign_start_s.max() / 3600)
    rel = ok.spark_action_s / ok.groupby(["method", "n", "block_size", "workers"]).spark_action_s.transform("median")
    key["drift_spearman"] = float(pd.Series(ok.elapsed_since_campaign_start_s.values).rank().corr(pd.Series(rel.values).rank()))  # Spearman = Pearson on ranks
    key["rel_iqr_spark_max"] = float(s[s.method == SPARK].rel_iqr_action.max())
    key["rel_iqr_spark_min"] = float(s[s.method == SPARK].rel_iqr_action.min())
    key["rel_iqr_numpy_local"] = {
        f"{r.method}_n{int(r.n)}_b{int(r.block_size)}": round(float(r.rel_iqr_action), 3)
        for _, r in s[s.method != SPARK].iterrows()}
    key["spark_minus_e2e_max_s"] = float((sp_ok.end_to_end_s - sp_ok.spark_action_s).max())
    key["spark_minus_e2e_min_s"] = float((sp_ok.end_to_end_s - sp_ok.spark_action_s).min())
    key["speedup_k2_range"] = [float(sparkdf[sparkdf.workers == 2].speedup_vs_w1.min()), float(sparkdf[sparkdf.workers == 2].speedup_vs_w1.max())]
    key["speedup_k4_range"] = [float(sparkdf[sparkdf.workers == 4].speedup_vs_w1.min()), float(sparkdf[sparkdf.workers == 4].speedup_vs_w1.max())]
    key["eff_k2_range"] = [float(sparkdf[sparkdf.workers == 2].efficiency_vs_w1.min()), float(sparkdf[sparkdf.workers == 2].efficiency_vs_w1.max())]
    key["eff_k4_range"] = [float(sparkdf[sparkdf.workers == 4].efficiency_vs_w1.min()), float(sparkdf[sparkdf.workers == 4].efficiency_vs_w1.max())]
    key["per_slot_n400"] = {f"b{int(r.block_size)}_k{int(r.workers)}": round(float(r.action_median_s / r.workers), 2) for _, r in sparkdf[sparkdf.n == n0].iterrows()}
    ratio = (sparkdf.shuffle_write_bytes_median / 2**20) / sparkdf.est_shuffle_mb
    key["shuffle_ratio_by_k"] = {int(k): [round(float(v.min()), 3), round(float(v.max()), 3)] for k, v in ratio.groupby(sparkdf.workers)}
    key["rest_stage_ms_n400_b100"] = {int(r.workers): float(r.stage_run_time_ms_median) for _, r in sparkdf[(sparkdf.n == n0) & (sparkdf.block_size == math.ceil(n0 / 4))].iterrows()}
    n2 = max(sizes)
    b2 = blocks4(n2)
    key["n2000"] = {
        "numpy": float(s[(s.method == NUMPY) & (s.n == n2)].action_median_s.iloc[0]),
        "local_b500": float(s[(s.method == LOCAL) & (s.n == n2) & (s.block_size == b2)].action_median_s.iloc[0]),
        "spark_k1": float(sp(n2, b2, 1).action_median_s),
        "spark_k2": float(sp(n2, b2, 2).action_median_s),
        "spark_k4": float(sp(n2, b2, 4).action_median_s),
        "a3_seq_ikj": float(a3row("seq", "ikj", 1, n2).MedianTime),
        "a3_omp_tile_p4": float(a3row("omp", "tile", 4, n2).MedianTime),
        "a3_omp_tile_best": float(a3[(a3.Size == n2) & (a3.Build == "omp") & (a3.Variant == "tile")].MedianTime.min()),
    }
    key["growth_with_n_4x4"] = {k: round(float(sp(n2, b2, k).action_median_s - sp(n0, blocks4(n0), k).action_median_s), 2) for k in (1, 2, 4)}
    # Shuffle growth per extra partition, as a fraction of the raw size of one matrix (8 n^2 bytes).
    frac = {}
    for n in sizes:
        for b in sorted(sparkdf[sparkdf.n == n].block_size.unique()):
            w1 = sp(n, b, 1).shuffle_write_bytes_median
            w4 = sp(n, b, 4).shuffle_write_bytes_median
            frac[f"n{n}_b{b}"] = round(float(((w4 - w1) / 3) / (8 * n * n)), 3)
    key["shuffle_slope_fraction_of_8n2"] = frac
    write(args.out / "key_numbers.json", json.dumps(key, indent=2))
    print(json.dumps(key, indent=2))


if __name__ == "__main__":
    main()
