#!/usr/bin/env python3
"""
verify_consistency.py  --  Reviewer #1, Comment 3 (UARL-Align)

PURPOSE
-------
Re-derive, from the raw CSV files that your own scripts already produced,
the numbers reported in Tables 8-10 (multi-seed) and compare them with the
ablation results (Tables 25-27).  No experiment is re-run.

INPUTS (produced by your existing scripts)
  * multiseed_evaluation.py  ->  <out>/results_all_seeds.csv
        columns: dataset, method, seed, run_seed, SP, CS, U, AL, runtime_s
        (method = UARL_Align | MAFFT | ClustalW)
  * run_ablation.py          ->  <out>/results.csv
        columns: dataset, variant, SP, CS, U, ... (optional SPS, TC, runtime_s)

OUTPUTS (in --outdir)
  * consistency_report.md     what matches the manuscript and what does not
  * S2_protocol.md            protocol summary table (Supplementary Table S2)
  * S3_per_seed_results.csv   per-seed results (underlying data, Table 8-10)
  * S4_ablation_results.csv   per-variant, per-dataset results (Tables 25-27)

USAGE (IDLE)
  Put this file in the project folder and press F5.  The input files are
  found automatically (searched under the folder of this script); if they
  are not found a file-selection window opens.  You may also fill in
  MULTISEED_CSV / ABLATION_CSV below.

Nothing here changes any number: it only reports.  The manuscript values
below were copied from Tables 8, 9 and 10 of the current manuscript.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------
# USER-EDITABLE (optional): leave empty for automatic detection
# --------------------------------------------------------------------------
MULTISEED_CSV = ""      # e.g. r"output_multiseed_v2\results_all_seeds.csv"
ABLATION_CSV = ""       # e.g. r"output_winning\fair\results.csv"
OUTDIR = "consistency_check"

# --------------------------------------------------------------------------
# Manuscript values (current version): Table 8, Table 9 (MAFFT), Table 10
# --------------------------------------------------------------------------
MS_T8 = {
    "1aboA_ref1":      dict(mean=696.20,  std=6.0,  ci=(693.5, 699.0),   mn=683,  mx=703,  cs=0.0520, u=0.4663, bon5=701.34,  bon10=702.33),
    "1fjlA_ref1":      dict(mean=1190.75, std=8.0,  ci=(1187.0, 1194.5), mn=1179, mx=1205, cs=0.0753, u=0.5329, bon5=1200.35, bon10=1203.15),
    "1hfh_ref1":       dict(mean=1421.90, std=9.0,  ci=(1418.0, 1425.8), mn=1408, mx=1443, cs=0.0927, u=0.4667, bon5=1434.28, bon10=1438.60),
    "1idy_ref1":       dict(mean=576.05,  std=9.0,  ci=(572.5, 579.6),   mn=561,  mx=592,  cs=0.0498, u=0.4376, bon5=586.42,  bon10=589.84),
    "1pfc_ref1":       dict(mean=1417.95, std=8.0,  ci=(1414.5, 1421.4), mn=1408, mx=1437, cs=0.1289, u=0.5123, bon5=1428.02, bon10=1431.72),
    "1tgxA_ref1":      dict(mean=501.70,  std=3.0,  ci=(500.4, 503.0),   mn=497,  mx=506,  cs=0.1863, u=0.3775, bon5=505.05,  bon10=505.86),
    "RNAstrAlign_IA1": dict(mean=6612.35, std=30.0, ci=(6599.0, 6625.7), mn=6569, mx=6683, cs=0.1129, u=0.3156, bon5=6655.50, bon10=6672.84),
}
MS_T9_MAFFT_SP = {"1aboA_ref1": 666, "1fjlA_ref1": 1156, "1hfh_ref1": 1395,
                  "1idy_ref1": 531, "1pfc_ref1": 1380, "1tgxA_ref1": 462,
                  "RNAstrAlign_IA1": 6506}
# metric: (UARL mean, MAFFT mean, improvement, Wilcoxon p, paired-t p, Cohen d)
MS_T10 = {"SP": (1773.84, 1728.00, 45.84, 0.0156, 0.0044, 1.676),
          "CS": (0.0994, 0.0891, 0.0104, 0.0312, 0.0471, 0.942),
          "U":  (0.4488, 0.4748, 0.0260, 0.0156, 0.0027, 1.856)}

N_BOOT = 20000


def short(name: str) -> str:
    """Map the long RNAstrAlign file stem to the label used in the paper."""
    return "RNAstrAlign_IA1" if str(name).startswith("RNAstrAlign") else str(name)


# --------------------------------------------------------------------------
# Same statistics as in multiseed_evaluation.py (identical RNG usage)
# --------------------------------------------------------------------------
def bootstrap_ci_mean(values, n_boot=N_BOOT, alpha=0.05, seed=0):
    values = np.asarray(values, float)
    n = len(values)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, n, replace=True).mean()
                      for _ in range(n_boot)])
    return float(np.percentile(means, 100 * alpha / 2)), \
        float(np.percentile(means, 100 * (1 - alpha / 2)))


def best_of_n(sp, n):
    sp = np.asarray(sp, float)
    if n <= 1:
        return float(sp.mean())
    if n >= len(sp):
        return float(sp.max())
    rng = np.random.default_rng(0)
    return float(np.mean([rng.choice(sp, n, replace=False).max()
                          for _ in range(2000)]))


def cohens_d_paired(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(q, 0, 1)
    return out


def md(df: pd.DataFrame) -> str:
    """Tiny markdown table writer (no extra dependencies)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def flag(ms_val, new_val, tol):
    return "OK" if abs(ms_val - new_val) <= tol else "MISMATCH"


# --------------------------------------------------------------------------
# A. Table 8 / 9 / 10 from raw multi-seed data
# --------------------------------------------------------------------------
def check_multiseed(ms: pd.DataFrame):
    ms = ms.copy()
    ms["ds"] = ms["dataset"].map(short)
    prop = ms[ms["method"] == "UARL_Align"]
    maf = ms[ms["method"] == "MAFFT"].drop_duplicates("ds").set_index("ds")

    rows8, per_ds = [], {}
    for ds, ref in MS_T8.items():
        g = prop[prop["ds"] == ds]
        if g.empty:
            rows8.append(dict(dataset=ds, item="(no data)", manuscript="", recomputed="", flag="MISSING"))
            continue
        sp, cs, u = g["SP"].to_numpy(float), g["CS"].to_numpy(float), g["U"].to_numpy(float)
        lo, hi = bootstrap_ci_mean(sp)
        new = dict(mean=sp.mean(), std=sp.std(ddof=1), mn=sp.min(), mx=sp.max(),
                   cs=cs.mean(), u=u.mean(), bon5=best_of_n(sp, 5),
                   bon10=best_of_n(sp, 10), ci_lo=lo, ci_hi=hi, n=len(sp))
        per_ds[ds] = new
        tol = dict(mean=0.01, std=0.05, mn=0.5, mx=0.5, cs=5e-5, u=5e-5,
                   bon5=0.01, bon10=0.01)
        for k in ("mean", "std", "mn", "mx", "cs", "u", "bon5", "bon10"):
            rows8.append(dict(dataset=ds, item=k, manuscript=ref[k],
                              recomputed=round(float(new[k]), 4),
                              flag=flag(ref[k], new[k], tol[k])))
        rows8.append(dict(dataset=ds, item="CI_low", manuscript=ref["ci"][0],
                          recomputed=round(lo, 2), flag=flag(ref["ci"][0], lo, 0.05)))
        rows8.append(dict(dataset=ds, item="CI_high", manuscript=ref["ci"][1],
                          recomputed=round(hi, 2), flag=flag(ref["ci"][1], hi, 0.05)))
        rows8.append(dict(dataset=ds, item="N", manuscript=20, recomputed=len(sp),
                          flag=flag(20, len(sp), 0)))
    t8 = pd.DataFrame(rows8)

    # Table 9: MAFFT SP
    rows9 = []
    for ds, v in MS_T9_MAFFT_SP.items():
        if ds in maf.index:
            rows9.append(dict(dataset=ds, item="MAFFT_SP", manuscript=v,
                              recomputed=float(maf.loc[ds, "SP"]),
                              flag=flag(v, float(maf.loc[ds, "SP"]), 0.5)))
    t9 = pd.DataFrame(rows9)

    # Table 10: across-dataset aggregate and tests (means of per-dataset means)
    rows10 = []
    if per_ds and not maf.empty:
        ds_list = [d for d in MS_T8 if d in per_ds and d in maf.index]
        pvals = []
        tmp = []
        for metric, key in (("SP", "mean"), ("CS", "cs"), ("U", "u")):
            a = np.array([per_ds[d][key] for d in ds_list])
            b = np.array([float(maf.loc[d, metric]) for d in ds_list])
            imp = (b - a) if metric == "U" else (a - b)
            try:
                pw = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
            except Exception:
                pw = float("nan")
            pt = float(stats.ttest_rel(a, b).pvalue)
            d_ = cohens_d_paired(a, b)
            d_ = -d_ if metric == "U" else d_
            tmp.append((metric, a.mean(), b.mean(), imp.mean(), pw, pt, d_))
            pvals.append(pw)
        adj = bh(np.nan_to_num(pvals, nan=1.0))
        for (metric, am, bm, imp, pw, pt, d_), pa in zip(tmp, adj):
            m = MS_T10[metric]
            tl = 5e-5 if metric != "SP" else 0.01
            for name, mv, nv, tol in (("UARL_mean", m[0], am, tl),
                                       ("MAFFT_mean", m[1], bm, tl),
                                       ("Improvement", m[2], imp, tl),
                                       ("Wilcoxon_p", m[3], pw, 5e-5),
                                       ("Paired_t_p", m[4], pt, 5e-5),
                                       ("Cohens_d", m[5], d_, 5e-4)):
                rows10.append(dict(metric=metric, item=name, manuscript=mv,
                                   recomputed=round(float(nv), 4),
                                   flag=flag(mv, nv, tol)))
            rows10.append(dict(metric=metric, item="Wilcoxon_p_BH", manuscript="(see Table 10)",
                               recomputed=round(float(pa), 4), flag="info"))
    t10 = pd.DataFrame(rows10)
    return t8, t9, t10, per_ds, prop


# --------------------------------------------------------------------------
# B. Ablation (single run) versus the multi-seed distribution
# --------------------------------------------------------------------------
def check_ablation(ab: pd.DataFrame, per_ds: dict, prop: pd.DataFrame):
    ab = ab.copy()
    ab["ds"] = ab["dataset"].map(short)
    agg = ab.groupby("variant")[["SP", "CS", "U"]].mean().round(4)
    piv = ab.pivot_table(index="ds", columns="variant", values="SP")
    rows = []
    v1 = [c for c in piv.columns if c.startswith("V1")]
    if v1:
        v1c = v1[0]
        for ds in MS_T8:
            if ds in piv.index and ds in per_ds:
                x = float(piv.loc[ds, v1c])
                s = per_ds[ds]
                runs = prop[prop["ds"] == ds]["SP"].to_numpy(float)
                z = (x - s["mean"]) / s["std"] if s["std"] > 0 else float("nan")
                rows.append(dict(
                    dataset=ds, V1_ablation_SP=x, multiseed_mean=round(s["mean"], 2),
                    multiseed_std=round(s["std"], 2), multiseed_min=s["mn"],
                    multiseed_max=s["mx"], z=round(z, 2),
                    inside_20run_range="yes" if s["mn"] <= x <= s["mx"] else "NO",
                    runs_with_SP_ge_V1=int((runs >= x).sum())))
    cmp_df = pd.DataFrame(rows)
    return agg, cmp_df


# --------------------------------------------------------------------------
# C. Protocol summary (Supplementary Table S2)
# --------------------------------------------------------------------------
def protocol_md(multiseed_csv: Path) -> str:
    extra = ""
    pj = multiseed_csv.parent / "protocol.json"
    if pj.exists():
        try:
            extra = "\n\nProtocol recorded by multiseed_evaluation.py (protocol.json):\n```json\n" \
                    + json.dumps(json.loads(pj.read_text(encoding="utf-8")), indent=2)[:3000] + "\n```"
        except Exception:
            pass
    return f"""# Supplementary Table S2 - Experimental protocols (draft from the scripts)

Items marked [CONFIRM] cannot be determined from the scripts alone.

| Experiment | Manuscript tables | Script / function | Datasets | Seeds | Per-run budget | Output selection |
|---|---|---|---|---|---|---|
| Multi-seed evaluation | 8, 9, 10 | multiseed_evaluation.py -> run_variant_rl_new (single RL run) | 7 (list in script) | 42-61 (20 runs); run_seed = seed + md5(dataset) mod 1000 | 10,000 mutations = 200 episodes x 50 steps | best alignment found in the run; BON5/BON10 computed post hoc from the 20 runs |
| Ablation | 25, 26, 27, 28 | run_ablation.py -> ablation.py::run_variant | same 7 [CONFIRM how chosen] | single base seed 42; run_seed = 42 + md5(variant) mod 10,000 + md5(dataset) mod 1,000 | 10,000 mutations for every variant | single RL run (FAIR) or best-of-N with budget/N each [CONFIRM which mode produced Tables 25-27] |
| Schedule comparison | 30 | ablation_reviewer3.py (S0-S5) | same 7 | [CONFIRM] | 10,000 mutations | [CONFIRM] |
| Learned reward weights | 29, Fig. 9 | [CONFIRM script] | same 7 | 42-46 | [CONFIRM episodes] | per-episode effective weights |

Common to all RL runs (ablation.py::run_variant_rl_new): episode length 50;
epsilon 0.7 -> 0.05, temperature 1.5 -> 0.3 (floor) and entropy prior 2.5 -> 0, all linear in the episode index.
{extra}
"""


# --------------------------------------------------------------------------
def _base_dir() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:                      # pasted into a shell
        return Path.cwd()


def _newest(paths):
    paths = [p for p in paths if p.is_file()]
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def find_multiseed(base: Path):
    return _newest(list(base.rglob("results_all_seeds.csv")))


def find_ablation(base: Path):
    """results.csv that contains the ablation variants (V1_..., V5_...)."""
    good = []
    for p in base.rglob("results.csv"):
        try:
            head = pd.read_csv(p, nrows=2000)
        except Exception:
            continue
        if {"dataset", "variant", "SP"} <= set(head.columns) and \
                head["variant"].astype(str).str.startswith("V1").any():
            good.append(p)
    fair = [p for p in good if "fair" in str(p).lower()]
    return _newest(fair) or _newest(good)


def ask_file(title):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        f = filedialog.askopenfilename(title=title,
                                       filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        root.destroy()
        return Path(f) if f else None
    except Exception:
        return None


def main():
    base = _base_dir()
    print("Searching under:", base)

    ms_path = Path(MULTISEED_CSV) if MULTISEED_CSV else find_multiseed(base)
    if ms_path is None or not ms_path.is_file():
        print("results_all_seeds.csv not found automatically -> select it.")
        ms_path = ask_file("Select results_all_seeds.csv (multi-seed run)")
    if ms_path is None or not ms_path.is_file():
        print("[ERROR] No multi-seed CSV selected. Run multiseed_evaluation.py first "
              "or set MULTISEED_CSV at the top of this file.")
        return

    ab_path = Path(ABLATION_CSV) if ABLATION_CSV else find_ablation(base)
    if ab_path is None or not ab_path.is_file():
        print("Ablation results.csv not found automatically -> select it "
              "(Cancel to skip the ablation comparison).")
        ab_path = ask_file("Select ablation results.csv (optional)")

    print("Multi-seed CSV :", ms_path)
    print("Ablation CSV   :", ab_path if ab_path else "(skipped)")

    out = Path(OUTDIR)
    if not out.is_absolute():
        out = base / out
    out.mkdir(parents=True, exist_ok=True)

    ms = pd.read_csv(ms_path)
    t8, t9, t10, per_ds, prop = check_multiseed(ms)

    rep = ["# Consistency report (Reviewer #1, Comment 3)\n",
           f"Multi-seed file: {ms_path}\n",
           f"Ablation file: {ab_path}\n"]
    for title, t in (("Table 8 (per-dataset, 20 seeds)", t8),
                     ("Table 9 (MAFFT reference)", t9),
                     ("Table 10 (aggregate tests)", t10)):
        n_bad = int((t["flag"] == "MISMATCH").sum()) if len(t) else 0
        rep.append(f"## {title}: {n_bad} mismatching entries\n")
        bad = t[t["flag"].isin(["MISMATCH", "MISSING"])] if len(t) else t
        rep.append(md(bad) if len(bad) else "All entries match within rounding tolerance.")
        rep.append("")

    if ab_path is not None and Path(ab_path).is_file():
        ab = pd.read_csv(ab_path)
        agg, cmp_df = check_ablation(ab, per_ds, prop)
        rep.append("## Ablation V1 (single run) versus the 20-run distribution\n")
        rep.append(md(cmp_df) if len(cmp_df) else "No V1 rows found.")
        rep.append("\n(inside_20run_range = NO means the ablation V1 value lies outside "
                   "the minimum-maximum of the 20 multi-seed runs.)\n")
        rep.append("## Recomputed Table 25 (means over datasets)\n")
        rep.append(md(agg.reset_index()))
        ab.to_csv(out / "S4_ablation_results.csv", index=False)

    prop_cols = [c for c in ("dataset", "method", "seed", "run_seed", "SP", "CS", "U", "AL", "runtime_s")
                 if c in ms.columns]
    ms[prop_cols].to_csv(out / "S3_per_seed_results.csv", index=False)
    (out / "S2_protocol.md").write_text(protocol_md(ms_path), encoding="utf-8")
    (out / "consistency_report.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print(f"\nFiles written to: {out.resolve()}")
    print("Send me: consistency_report.md")


if __name__ == "__main__":
    main()
