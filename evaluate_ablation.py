import os, glob, itertools
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

# ==========================================
# 1. Paths
# ==========================================
BASE_DIR = r"E:\PhD\1. first semester\Dr Mansouri\#6\Revised\#2nd_Revise14050917\Supp\output"
ALIGN_DIR = os.path.join(BASE_DIR, "alignments")
REF_DIR = os.path.join(BASE_DIR, "reference")
RESULTS_CSV = os.path.join(BASE_DIR, "results.csv")
STATS_FILE = os.path.join(BASE_DIR, "statistical_tests.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "final_evaluation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASETS = sorted(d for d in os.listdir(ALIGN_DIR)
                  if os.path.isdir(os.path.join(ALIGN_DIR, d)))
VERSIONS = [f"V{i}" for i in range(10)]
GAPS = "-."


# ==========================================
# 2. FASTA + matching by sequence CONTENT
# ==========================================
def read_fasta(path):
    """Returns list of (header, sequence) in file order (duplicates of names are kept)."""
    out, name, buf = [], None, []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    out.append((name, "".join(buf)))
                name, buf = line[1:].strip(), []
            elif name is not None:
                buf.append(line)
    if name is not None:
        out.append((name, "".join(buf)))
    return out


def ungapped(seq):
    return "".join(c for c in seq if c not in GAPS)


def norm(seq):
    """Normalized ungapped residues (case-insensitive, U==T so RNA/DNA does not matter)."""
    return ungapped(seq).upper().replace("U", "T")


def match_sequences(ref, test):
    """
    Pair reference sequences with alignment sequences WITHOUT relying on names.
    1) identical ungapped residues  2) fallback: same order if all lengths agree.
    Returns (pairs [(ref_idx, test_idx)], method)
    """
    pool = {}
    for j, (_, s) in enumerate(test):
        pool.setdefault(norm(s), []).append(j)

    pairs, used = [], set()
    for i, (_, s) in enumerate(ref):
        for j in pool.get(norm(s), []):
            if j not in used:
                pairs.append((i, j))
                used.add(j)
                break
    if len(pairs) == len(ref):
        return pairs, "content"

    if len(ref) == len(test) and all(len(norm(a[1])) == len(norm(b[1])) for a, b in zip(ref, test)):
        return [(i, i) for i in range(len(ref))], "order(+length)"

    return pairs, "content-partial"


# ==========================================
# 3. SPS / TC
# ==========================================
def residue_columns(seq):
    return [c for c, ch in enumerate(seq) if ch not in GAPS]


def calculate_sps_tc(aln_file, ref_file):
    ref, test = read_fasta(ref_file), read_fasta(aln_file)
    pairs, method = match_sequences(ref, test)
    if len(pairs) < 2:
        return np.nan, np.nan, f"no sequence match (ref={len(ref)}, aln={len(test)})", method
    note = "" if method != "content-partial" else f"partial match {len(pairs)}/{len(ref)}"

    ref_cols = [residue_columns(ref[i][1]) for i, _ in pairs]
    test_cols = [residue_columns(test[j][1]) for _, j in pairs]

    # sanity: residue counts must agree
    if any(len(a) != len(b) for a, b in zip(ref_cols, test_cols)):
        return np.nan, np.nan, "residue count mismatch after matching", method

    # members of every reference column: list of (seq_idx, residue_idx)
    members = {}
    for k, cols in enumerate(ref_cols):
        for r, c in enumerate(cols):
            members.setdefault(c, []).append((k, r))

    # number of residues in each test column (for TC)
    test_count = Counter(c for cols in test_cols for c in cols)

    pairs_total = pairs_ok = cols_total = cols_ok = 0
    for mem in members.values():
        n = len(mem)
        if n < 2:
            continue                      # a column with <2 residues carries no information
        cols_total += 1
        pairs_total += n * (n - 1) // 2
        tc = [test_cols[k][r] for k, r in mem]
        cnt = Counter(tc)
        pairs_ok += sum(v * (v - 1) // 2 for v in cnt.values())
        if len(cnt) == 1 and test_count[tc[0]] == n:
            cols_ok += 1

    sps = pairs_ok / pairs_total if pairs_total else np.nan
    tc_ = cols_ok / cols_total if cols_total else np.nan
    return sps, tc_, note, method


def process_all_alignments():
    rows = []
    for ds in DATASETS:
        ref_file = os.path.join(REF_DIR, f"{ds}.fasta")
        ref_exists = os.path.exists(ref_file)
        if not ref_exists:
            print(f"[!] reference not found for {ds} -> SPS/TC = NaN")
        for v in VERSIONS:
            files = glob.glob(os.path.join(ALIGN_DIR, ds, f"{ds}_{v}_*.fasta"))
            row = {"Dataset": ds, "Version": v, "SPS": np.nan, "TC": np.nan,
                   "Match": "", "Note": ""}
            if not files:
                row["Note"] = "alignment file missing"
            elif not ref_exists:
                row["Note"] = "reference file not found"
            else:
                row["SPS"], row["TC"], row["Note"], row["Match"] = calculate_sps_tc(files[0], ref_file)
            rows.append(row)
    return pd.DataFrame(rows)


# ==========================================
# 4. Runtime from results.csv (run_info.json only holds the TOTAL runtime)
# ==========================================
def extract_runtimes():
    df = pd.read_csv(RESULTS_CSV)
    df["Version"] = df["variant"].str.extract(r"^(V\d+)")
    out = df[["dataset", "Version", "runtime_s"]].rename(
        columns={"dataset": "Dataset", "runtime_s": "Runtime_Seconds"})
    print(f"[ok] runtime rows: {len(out)}  | sum = {out['Runtime_Seconds'].sum():.1f}s")
    return out


# ==========================================
# 5. Holm-Bonferroni (existing tests + new SPS/TC tests)
# ==========================================
def holm_existing():
    df = pd.read_csv(STATS_FILE)
    out = []
    for m, sub in df.groupby("metric"):
        sub = sub.copy()
        rej, p, _, _ = multipletests(sub["p_value"].values, alpha=0.05, method="holm")
        sub["p_value_holm"], sub["Significant_Holm"] = p, rej
        sub["Significant_Raw"] = sub["p_value"] < 0.05
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def holm_sps_tc(merged):
    """Wilcoxon of V1 vs every other variant on SPS and TC (datasets with a reference only)."""
    rows = []
    for metric in ["SPS", "TC"]:
        piv = merged.pivot(index="Dataset", columns="Version", values=metric).dropna(subset=["V1"])
        part = []
        for v in VERSIONS:
            if v == "V1" or v not in piv:
                continue
            x = piv[["V1", v]].dropna()
            d = x["V1"] - x[v]
            p = np.nan if (len(x) < 2 or (d == 0).all()) else wilcoxon(x["V1"], x[v]).pvalue
            part.append({"variant": v, "metric": metric, "n_datasets": len(x),
                         "mean_V1": x["V1"].mean(), "mean_variant": x[v].mean(),
                         "delta": d.mean(), "p_value": p})
        part = pd.DataFrame(part)
        ok = part["p_value"].notna()
        if ok.any():
            _, ph, _, _ = multipletests(part.loc[ok, "p_value"], alpha=0.05, method="holm")
            part.loc[ok, "p_value_holm"] = ph
            part.loc[ok, "Significant_Holm"] = ph < 0.05
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


# ==========================================
# 6. Main
# ==========================================
if __name__ == "__main__":
    df_sps = process_all_alignments()
    df_rt = extract_runtimes()
    merged = df_sps.merge(df_rt, on=["Dataset", "Version"], how="outer")

    # delta vs seed (V0)
    seed = merged[merged.Version == "V0"].set_index("Dataset")
    for m in ["SPS", "TC"]:
        merged[f"delta_{m}_vs_seed"] = merged[m] - merged["Dataset"].map(seed[m])

    enc = "utf-8-sig"
    df_sps.to_csv(os.path.join(OUTPUT_DIR, "sps_tc_results.csv"), index=False, encoding=enc)
    df_rt.to_csv(os.path.join(OUTPUT_DIR, "runtime_results.csv"), index=False, encoding=enc)
    merged.to_csv(os.path.join(OUTPUT_DIR, "final_merged_results.csv"), index=False, encoding=enc)
    holm_existing().to_csv(os.path.join(OUTPUT_DIR, "statistical_tests_holm.csv"), index=False, encoding=enc)
    holm_sps_tc(merged).to_csv(os.path.join(OUTPUT_DIR, "sps_tc_tests_holm.csv"), index=False, encoding=enc)

    print("\nMatch methods used:\n", df_sps["Match"].value_counts(dropna=False))
    print("\nSPS/TC summary by variant:")
    print(merged.groupby("Version")[["SPS", "TC", "Runtime_Seconds"]].mean().round(4))
    print(f"\nOutputs: {OUTPUT_DIR}")
