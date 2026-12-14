# -*- coding: utf-8 -*-
"""
UARL-Align: final ablation statistics and manuscript tables
-----------------------------------------------------------
Creates:
  1) Table30_internal_Wilcoxon_effect_sizes.csv
  2) Table31_reference_Wilcoxon_effect_sizes.csv
  3) Table32_SPS_TC_means.csv
  4) Table33_runtime_summary.csv
  5) UARL_Align_statistical_tables.xlsx
  6) supporting audit CSV files

IMPORTANT:
- Internal SP/CS/U effect sizes require per-dataset, per-variant values.
  Preferred input: internal_metrics_by_dataset.csv with columns:
      Dataset, Version, SP, CS, U
  Alternatively, results.csv can be used if it already contains SP, CS, U.
- If neither file contains those columns, the script falls back to
  statistical_tests.csv for p-values and means, but cannot calculate
  rank-biserial effect sizes. It leaves them blank rather than inventing them.
- SPS/TC are recalculated from the alignment FASTA files and references.
- Holm correction is applied to one family of 27 internal tests and one
  family of 18 reference-based tests, as described in the manuscript.
"""

import os
import glob
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. PATHS
# ============================================================
BASE_DIR = (
    r"E:\PhD\1. first semester\Dr Mansouri\#6\Revised"
    r"\#2nd_Revise14050917\Supp\output"
)

ALIGN_DIR = os.path.join(BASE_DIR, "alignments")
REF_DIR = os.path.join(BASE_DIR, "reference")
RESULTS_CSV = os.path.join(BASE_DIR, "results.csv")
STATS_FILE = os.path.join(BASE_DIR, "statistical_tests.csv")

# Create this file if results.csv does not contain SP, CS, and U.
# Required columns: Dataset, Version, SP, CS, U
INTERNAL_METRICS_FILE = os.path.join(
    BASE_DIR, "internal_metrics_by_dataset.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "final_evaluation")
os.makedirs(OUTPUT_DIR, exist_ok=True)

VERSIONS = [f"V{i}" for i in range(10)]
GAPS = "-."
ALPHA = 0.05
ENCODING = "utf-8-sig"


# ============================================================
# 2. GENERAL HELPERS
# ============================================================
def find_column(df, candidates):
    """Find a column case-insensitively from a list of possible names."""
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        key = candidate.strip().lower()
        if key in lookup:
            return lookup[key]
    return None


def normalize_version(value):
    if pd.isna(value):
        return np.nan
    value = str(value).strip()
    if value.startswith("V"):
        return value
    return value


def read_csv_if_exists(path, required=False):
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(path)
        return None
    return pd.read_csv(path)


def safe_wilcoxon(differences):
    """
    Two-sided paired Wilcoxon signed-rank test.
    Zero differences are excluded (zero_method='wilcox').
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.allclose(d, 0.0):
        return np.nan
    try:
        return float(
            wilcoxon(
                d,
                zero_method="wilcox",
                correction=False,
                alternative="two-sided",
                method="auto"
            ).pvalue
        )
    except TypeError:
        # Compatibility with older SciPy versions using 'mode'
        return float(
            wilcoxon(
                d,
                zero_method="wilcox",
                correction=False,
                alternative="two-sided",
                mode="auto"
            ).pvalue
        )


def paired_rank_biserial(differences):
    """
    Matched-pairs rank-biserial correlation for paired differences.

    Positive differences are defined as favoring V1 before this function
    is called. Zero differences are excluded, matching zero_method='wilcox'.

    r_rb = (sum positive ranks - sum negative ranks) /
           (sum positive ranks + sum negative ranks)

    Range: [-1, +1]. Positive values favor V1.
    """
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    d = d[~np.isclose(d, 0.0)]

    if len(d) == 0:
        return np.nan

    ranks = rankdata(np.abs(d), method="average")
    w_positive = ranks[d > 0].sum()
    w_negative = ranks[d < 0].sum()
    denom = w_positive + w_negative

    if denom == 0:
        return np.nan
    return float((w_positive - w_negative) / denom)


def holm_adjust_table(df, p_col, family_name):
    """Apply Holm correction to all non-missing p-values in one family."""
    out = df.copy()
    out["p_value_holm"] = np.nan
    out["Significant_Holm"] = False

    valid = out[p_col].notna() & np.isfinite(out[p_col].astype(float))
    if valid.any():
        reject, adjusted, _, _ = multipletests(
            out.loc[valid, p_col].astype(float).values,
            alpha=ALPHA,
            method="holm"
        )
        out.loc[valid, "p_value_holm"] = adjusted
        out.loc[valid, "Significant_Holm"] = reject

    out["Correction_Family"] = family_name
    return out


# ============================================================
# 3. FASTA READING AND SEQUENCE MATCHING
# ============================================================
def read_fasta(path):
    """Read FASTA while retaining sequence order and duplicate headers."""
    records, name, buffer = [], None, []
    with open(path, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(buffer)))
                name, buffer = line[1:].strip(), []
            elif name is not None:
                buffer.append(line)
    if name is not None:
        records.append((name, "".join(buffer)))
    return records


def ungapped(sequence):
    return "".join(ch for ch in sequence if ch not in GAPS)


def normalized_ungapped(sequence):
    return ungapped(sequence).upper().replace("U", "T")


def match_sequences(reference, test):
    """
    Match sequences by normalized ungapped sequence content.
    If complete content matching fails, use same-order matching only when
    sequence counts and corresponding ungapped lengths agree.
    """
    pool = {}
    for j, (_, sequence) in enumerate(test):
        pool.setdefault(normalized_ungapped(sequence), []).append(j)

    pairs, used = [], set()
    for i, (_, sequence) in enumerate(reference):
        key = normalized_ungapped(sequence)
        for j in pool.get(key, []):
            if j not in used:
                pairs.append((i, j))
                used.add(j)
                break

    if len(pairs) == len(reference) == len(test):
        return pairs, "content"

    if (
        len(reference) == len(test)
        and all(
            len(normalized_ungapped(a[1])) ==
            len(normalized_ungapped(b[1]))
            for a, b in zip(reference, test)
        )
    ):
        return [(i, i) for i in range(len(reference))], "order(+length)"

    return pairs, "content-partial"


# ============================================================
# 4. SPS / TC
# ============================================================
def residue_columns(sequence):
    return [i for i, ch in enumerate(sequence) if ch not in GAPS]


def calculate_sps_tc(alignment_file, reference_file):
    reference = read_fasta(reference_file)
    test = read_fasta(alignment_file)
    pairs, method = match_sequences(reference, test)

    if len(pairs) < 2:
        return np.nan, np.nan, (
            f"insufficient sequence matches: ref={len(reference)}, "
            f"alignment={len(test)}"
        ), method

    note = ""
    if method == "content-partial":
        note = f"partial sequence matching: {len(pairs)}/{len(reference)}"

    ref_cols = [residue_columns(reference[i][1]) for i, _ in pairs]
    test_cols = [residue_columns(test[j][1]) for _, j in pairs]

    if any(len(a) != len(b) for a, b in zip(ref_cols, test_cols)):
        return np.nan, np.nan, "residue count mismatch", method

    # Reference-column membership: (matched-sequence index, residue index)
    reference_members = {}
    for seq_idx, columns in enumerate(ref_cols):
        for residue_idx, col in enumerate(columns):
            reference_members.setdefault(col, []).append(
                (seq_idx, residue_idx)
            )

    test_column_counts = Counter(
        col for columns in test_cols for col in columns
    )

    pairs_total = 0
    pairs_correct = 0
    informative_ref_columns = 0
    correct_ref_columns = 0

    for members in reference_members.values():
        n_members = len(members)
        if n_members < 2:
            continue

        informative_ref_columns += 1
        pairs_total += n_members * (n_members - 1) // 2

        corresponding_test_cols = [
            test_cols[seq_idx][residue_idx]
            for seq_idx, residue_idx in members
        ]
        counts = Counter(corresponding_test_cols)

        pairs_correct += sum(
            count * (count - 1) // 2 for count in counts.values()
        )

        if (
            len(counts) == 1
            and test_column_counts[corresponding_test_cols[0]] == n_members
        ):
            correct_ref_columns += 1

    sps = pairs_correct / pairs_total if pairs_total else np.nan
    tc = (
        correct_ref_columns / informative_ref_columns
        if informative_ref_columns else np.nan
    )
    return sps, tc, note, method


def process_all_alignments():
    if not os.path.isdir(ALIGN_DIR):
        raise FileNotFoundError(f"Alignment directory not found: {ALIGN_DIR}")

    datasets = sorted(
        d for d in os.listdir(ALIGN_DIR)
        if os.path.isdir(os.path.join(ALIGN_DIR, d))
    )

    rows = []
    for dataset in datasets:
        reference_file = os.path.join(REF_DIR, f"{dataset}.fasta")
        reference_exists = os.path.exists(reference_file)

        if not reference_exists:
            print(
                f"[INFO] No reference for {dataset}; SPS/TC set to NaN."
            )

        for version in VERSIONS:
            pattern = os.path.join(
                ALIGN_DIR, dataset, f"{dataset}_{version}_*.fasta"
            )
            files = sorted(glob.glob(pattern))

            row = {
                "Dataset": dataset,
                "Version": version,
                "SPS": np.nan,
                "TC": np.nan,
                "Match": "",
                "Note": ""
            }

            if not files:
                row["Note"] = "alignment file missing"
            elif not reference_exists:
                row["Note"] = "reference file not found"
            else:
                # The first matching file is used, as in the original script.
                sps, tc, note, method = calculate_sps_tc(
                    files[0], reference_file
                )
                row.update({
                    "SPS": sps,
                    "TC": tc,
                    "Match": method,
                    "Note": note,
                    "Alignment_File": files[0]
                })
            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 5. RUNTIME
# ============================================================
def extract_runtimes():
    df = read_csv_if_exists(RESULTS_CSV, required=True)

    dataset_col = find_column(df, ["dataset", "Dataset"])
    version_col = find_column(df, ["Version", "variant", "Variant"])
    runtime_col = find_column(
        df, ["runtime_s", "Runtime_Seconds", "runtime", "Runtime"]
    )

    if not all([dataset_col, version_col, runtime_col]):
        raise ValueError(
            "results.csv must contain dataset, variant/Version, "
            "and runtime_s columns."
        )

    out = df[[dataset_col, version_col, runtime_col]].copy()
    out.columns = ["Dataset", "Version", "Runtime_Seconds"]
    out["Version"] = out["Version"].astype(str).str.extract(
        r"(V\d+)", expand=False
    )
    out["Runtime_Seconds"] = pd.to_numeric(
        out["Runtime_Seconds"], errors="coerce"
    )
    out = out.dropna(subset=["Dataset", "Version", "Runtime_Seconds"])

    print(
        f"[OK] Runtime rows: {len(out)}; "
        f"total runtime = {out['Runtime_Seconds'].sum():.2f} s"
    )
    return out


# ============================================================
# 6. INTERNAL SP / CS / U DATA
# ============================================================
def load_internal_metrics():
    """
    Load per-dataset/per-version SP, CS, U values.
    Preferred: internal_metrics_by_dataset.csv.
    Fallback: results.csv if it contains all three metrics.
    """
    candidate_files = [INTERNAL_METRICS_FILE, RESULTS_CSV]

    for path in candidate_files:
        if not os.path.exists(path):
            continue

        df = pd.read_csv(path)
        dataset_col = find_column(df, ["Dataset", "dataset"])
        version_col = find_column(df, ["Version", "variant", "Variant"])
        sp_col = find_column(df, ["SP", "sp"])
        cs_col = find_column(df, ["CS", "cs"])
        u_col = find_column(df, ["U", "uncertainty", "mean_entropy"])

        if all([dataset_col, version_col, sp_col, cs_col, u_col]):
            out = df[[dataset_col, version_col, sp_col, cs_col, u_col]].copy()
            out.columns = ["Dataset", "Version", "SP", "CS", "U"]
            out["Version"] = out["Version"].astype(str).str.extract(
                r"(V\d+)", expand=False
            )
            for metric in ["SP", "CS", "U"]:
                out[metric] = pd.to_numeric(out[metric], errors="coerce")
            out = out.dropna(subset=["Dataset", "Version"])
            print(f"[OK] Internal per-dataset metrics loaded from: {path}")
            return out

    print(
        "\n[WARNING] Per-dataset SP/CS/U values were not found.\n"
        "The internal table will be built from statistical_tests.csv if "
        "possible, but rank-biserial effect sizes cannot be calculated.\n"
        "To calculate them, provide internal_metrics_by_dataset.csv with "
        "columns: Dataset, Version, SP, CS, U."
    )
    return None


def calculate_internal_tests(internal):
    rows = []
    for metric in ["SP", "CS", "U"]:
        pivot = internal.pivot_table(
            index="Dataset",
            columns="Version",
            values=metric,
            aggfunc="mean"
        )

        for version in VERSIONS:
            if version == "V1" or version not in pivot.columns:
                continue
            if "V1" not in pivot.columns:
                continue

            paired = pivot[["V1", version]].dropna()
            if metric == "U":
                # Positive means lower uncertainty for V1.
                differences = paired[version].values - paired["V1"].values
            else:
                # Positive means higher SP/CS for V1.
                differences = paired["V1"].values - paired[version].values

            p_value = safe_wilcoxon(differences)
            effect = paired_rank_biserial(differences)

            rows.append({
                "Comparison": f"V1 vs. {version}",
                "Metric": metric,
                "n_datasets": len(paired),
                "V1_mean": paired["V1"].mean(),
                "Ablation_mean": paired[version].mean(),
                "Difference": np.mean(differences) if len(differences) else np.nan,
                "Raw_p_value": p_value,
                "r_rb": effect
            })

    result = pd.DataFrame(rows)
    if len(result) != 27:
        warnings.warn(
            f"Expected 27 internal tests, but generated {len(result)}. "
            "Check that all 7 datasets and V0-V9 values are present."
        )

    result = holm_adjust_table(
        result, "Raw_p_value", "27 internal tests (SP, CS, U)"
    )
    result["Significant"] = np.where(
        result["Significant_Holm"], "Yes", "No"
    )
    return result


def load_existing_internal_stats():
    """
    Fallback for an existing statistical_tests.csv.
    Supports the original script's p_value and metric columns.
    Effect sizes remain NaN because paired raw observations are unavailable.
    """
    df = read_csv_if_exists(STATS_FILE, required=False)
    if df is None:
        return None

    metric_col = find_column(df, ["metric", "Metric"])
    p_col = find_column(df, ["p_value", "Raw_p_value", "p"])
    comparison_col = find_column(
        df, ["comparison", "Comparison", "variant", "Variant"]
    )

    if metric_col is None or p_col is None:
        print("[WARNING] statistical_tests.csv has no recognizable metric/p.")
        return None

    out = df.copy()
    out["Metric"] = out[metric_col].astype(str)
    out["Raw_p_value"] = pd.to_numeric(out[p_col], errors="coerce")
    if comparison_col:
        out["Comparison"] = out[comparison_col].astype(str)
    else:
        out["Comparison"] = ""

    # Retain useful columns if present.
    aliases = {
        "V1_mean": ["V1_mean", "mean_V1", "V1 mean"],
        "Ablation_mean": [
            "Ablation_mean", "mean_variant", "Ablation mean"
        ],
        "Difference": ["Difference", "delta", "improvement"]
    }
    for target, candidates in aliases.items():
        col = find_column(out, candidates)
        out[target] = out[col] if col else np.nan

    out["r_rb"] = np.nan
    out = holm_adjust_table(
        out, "Raw_p_value", "27 internal tests (SP, CS, U)"
    )
    out["Significant"] = np.where(
        out["Significant_Holm"], "Yes", "No"
    )
    return out


# ============================================================
# 7. REFERENCE-BASED SPS / TC TESTS
# ============================================================
def calculate_reference_tests(merged):
    rows = []

    for metric in ["SPS", "TC"]:
        pivot = merged.pivot_table(
            index="Dataset",
            columns="Version",
            values=metric,
            aggfunc="mean"
        )

        for version in VERSIONS:
            if version == "V1" or version not in pivot.columns:
                continue
            if "V1" not in pivot.columns:
                continue

            paired = pivot[["V1", version]].dropna()
            # Positive differences favor V1.
            differences = paired["V1"].values - paired[version].values

            p_value = safe_wilcoxon(differences)
            effect = paired_rank_biserial(differences)

            rows.append({
                "Comparison": f"V1 vs. {version}",
                "Metric": metric,
                "n_datasets": len(paired),
                "V1_mean": paired["V1"].mean(),
                "Ablation_mean": paired[version].mean(),
                "Difference": (
                    np.mean(differences) if len(differences) else np.nan
                ),
                "Raw_p_value": p_value,
                "r_rb": effect
            })

    result = pd.DataFrame(rows)
    if len(result) != 18:
        warnings.warn(
            f"Expected 18 reference-based tests, but generated {len(result)}. "
            "Check reference availability and alignment outputs."
        )

    result = holm_adjust_table(
        result, "Raw_p_value", "18 reference-based tests (SPS, TC)"
    )
    result["Significant"] = np.where(
        result["Significant_Holm"], "Yes", "No"
    )
    return result


# ============================================================
# 8. SUMMARY TABLES
# ============================================================
def create_sps_tc_summary(merged):
    # Mean SPS/TC use reference-available datasets only.
    # Runtime mean uses all datasets with runtime values.
    summary = (
        merged.groupby("Version")
        .agg(
            Mean_SPS=("SPS", "mean"),
            N_SPS=("SPS", "count"),
            Mean_TC=("TC", "mean"),
            N_TC=("TC", "count"),
            Mean_Runtime_Seconds=("Runtime_Seconds", "mean"),
            N_Runtime=("Runtime_Seconds", "count")
        )
        .reindex(VERSIONS)
        .reset_index()
    )

    summary["Mean_SPS"] = summary["Mean_SPS"].round(4)
    summary["Mean_TC"] = summary["Mean_TC"].round(4)
    summary["Mean_Runtime_Seconds"] = (
        summary["Mean_Runtime_Seconds"].round(4)
    )
    return summary


def create_runtime_summary(merged):
    summary = (
        merged.groupby("Version")["Runtime_Seconds"]
        .agg(["mean", "std", "count"])
        .reindex(VERSIONS)
        .reset_index()
    )
    summary.columns = [
        "Version", "Mean_Runtime_Seconds", "SD_Runtime_Seconds", "N"
    ]

    v1_mean = summary.loc[
        summary["Version"] == "V1", "Mean_Runtime_Seconds"
    ]
    if len(v1_mean) and pd.notna(v1_mean.iloc[0]) and v1_mean.iloc[0] != 0:
        summary["Relative_to_V1"] = (
            summary["Mean_Runtime_Seconds"] / v1_mean.iloc[0]
        )
    else:
        summary["Relative_to_V1"] = np.nan

    return summary.round(4)


# ============================================================
# 9. EXPORT TABLES
# ============================================================
def export_outputs(
    sps_results, runtimes, merged,
    internal_table, reference_table,
    sps_tc_summary, runtime_summary
):
    files = {}

    def save_csv(df, filename):
        path = os.path.join(OUTPUT_DIR, filename)
        df.to_csv(path, index=False, encoding=ENCODING)
        files[filename] = path

    save_csv(sps_results, "sps_tc_results.csv")
    save_csv(runtimes, "runtime_results.csv")
    save_csv(merged, "final_merged_results.csv")
    save_csv(internal_table, "Table30_internal_Wilcoxon_effect_sizes.csv")
    save_csv(reference_table, "Table31_reference_Wilcoxon_effect_sizes.csv")
    save_csv(sps_tc_summary, "Table32_SPS_TC_means.csv")
    save_csv(runtime_summary, "Table33_runtime_summary.csv")

    # Excel workbook with one sheet per manuscript/supporting table.
    excel_path = os.path.join(
        OUTPUT_DIR, "UARL_Align_statistical_tables.xlsx"
    )
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        internal_table.to_excel(
            writer, sheet_name="Table30_Internal", index=False
        )
        reference_table.to_excel(
            writer, sheet_name="Table31_Reference", index=False
        )
        sps_tc_summary.to_excel(
            writer, sheet_name="Table32_SPS_TC_Means", index=False
        )
        runtime_summary.to_excel(
            writer, sheet_name="Table33_Runtime", index=False
        )
        sps_results.to_excel(
            writer, sheet_name="SPS_TC_Dataset_Values", index=False
        )
        merged.to_excel(
            writer, sheet_name="Merged_Audit", index=False
        )

        # Basic readable formatting.
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for column_cells in ws.columns:
                max_length = 0
                col_letter = column_cells[0].column_letter
                for cell in column_cells:
                    value = "" if cell.value is None else str(cell.value)
                    max_length = max(max_length, len(value))
                ws.column_dimensions[col_letter].width = min(
                    max(max_length + 2, 12), 34
                )

    files[os.path.basename(excel_path)] = excel_path

    print("\n[OK] Output files:")
    for name, path in files.items():
        print(f"  {name}: {path}")


# ============================================================
# 10. MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("UARL-Align statistical analysis and manuscript table generation")
    print("=" * 70)

    # Reference-based metrics and runtime
    sps_results = process_all_alignments()
    runtimes = extract_runtimes()
    merged = sps_results.merge(
        runtimes, on=["Dataset", "Version"], how="outer"
    )

    # Internal metrics: raw paired values preferred
    internal_data = load_internal_metrics()
    if internal_data is not None:
        internal_table = calculate_internal_tests(internal_data)
        internal_source = "raw per-dataset SP/CS/U values"
    else:
        internal_table = load_existing_internal_stats()
        internal_source = "statistical_tests.csv (effect sizes unavailable)"

    if internal_table is None:
        raise RuntimeError(
            "Could not create the internal statistical table. "
            "Provide internal_metrics_by_dataset.csv or a valid "
            "statistical_tests.csv."
        )

    # SPS/TC tests use one family of 18 tests (not separate families of 9).
    reference_table = calculate_reference_tests(merged)

    sps_tc_summary = create_sps_tc_summary(merged)
    runtime_summary = create_runtime_summary(merged)

    export_outputs(
        sps_results,
        runtimes,
        merged,
        internal_table,
        reference_table,
        sps_tc_summary,
        runtime_summary
    )

    print("\nInternal statistics source:", internal_source)
    print("\nInternal statistical table:")
    print(internal_table.to_string(index=False))
    print("\nReference-based statistical table:")
    print(reference_table.to_string(index=False))
    print("\nSPS/TC and runtime means:")
    print(sps_tc_summary.to_string(index=False))

    print("\nCompleted.")
