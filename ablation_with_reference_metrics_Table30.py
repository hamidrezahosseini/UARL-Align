"""
ablation_with_reference_metrics.py

Addresses Reviewer comment 5:
  - SPS (Sum-of-Pairs against reference) computed for every variant/seed
  - TC  (Total Consistency against reference) computed likewise
  - Actual runtime reported per variant / dataset
  - Number of mutations reported (to confirm equal budget)
  - Benjamini–Hochberg correction for multiple comparisons
  - Per-dataset tables (SP, SPS, TC, runtime) for full transparency
  - Head-to-head vs S0 and vs S2 with Wilcoxon + BH + Cohen's d

Fixes vs. previous version:
  - compute_sps no longer requires equal column counts
    (SPS is defined on aligned residue pairs, not on alignment length)
  - Reference pairs precomputed once per dataset → fast even on RNA (416 seqs)
  - TC computed independently (not gated by SPS)
  - Diagnostic message reports which sequence has mismatched residue count

Assumes:
  input/{dataset}.fasta       : unaligned sequences
  reference/{dataset}.fasta   : reference alignment (FASTA format)
"""

from __future__ import annotations

import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as base_cfg
from fasta_io import read_fasta
from mafft_seed import run_mafft
from scoring import sum_of_pairs
from uncertainty import alignment_uncertainty, infer_sequence_type

from ablation import (
    make_cfg,
    ColumnOperatorPolicy,
    compute_column_features,
    apply_rl_mutation,
    _validate_candidate,
    _local_entropy_change,
    _stable_hash,
    compute_metrics,
)


# ===========================================================================
# Config
# ===========================================================================

INPUT_DIR     = "input"
REFERENCE_DIR = "reference"
OUTPUT_DIR    = "output_schedule_reference"

BUDGET     = 10000
N_SEEDS    = 5
SEED_START = 42
QUICK_MODE = False

DEFAULT_DATASETS = [
    "1aboA_ref1",
    "1fjlA_ref1",
    "1hfh_ref1",
    "1idy_ref1",
    "1pfc_ref1",
    "1tgxA_ref1",
    "RNAstrAlign_group_I_intron_database__IA1",
]

EPS_MAX, EPS_MIN_DEFAULT = 0.7, 0.05
TEMP_MAX, TEMP_MIN       = 1.5, 0.3
PRIOR_MAX, PRIOR_MIN     = 2.5, 0.0

GAP_CHARS = set("-.")
METRICS   = ["SP", "SPS", "TC", "CS", "U"]


# ===========================================================================
# Schedules
# ===========================================================================

@dataclass
class ScheduleConfig:
    name: str
    description: str
    t_switch: Optional[float]
    decay_lambda: float = 6.0
    eps_min: float = 0.05


SCHEDULES: Dict[str, ScheduleConfig] = {
    "S0_pure_explore": ScheduleConfig(
        "S0_pure_explore", "Single-phase: ε = 0.7 throughout", None),
    "S1_pure_exploit": ScheduleConfig(
        "S1_pure_exploit", "Single-phase: ε = 0.05 throughout", None),
    "S2_two_phase_T2": ScheduleConfig(
        "S2_two_phase_T2",
        "Two-phase: switch 50%, λ=6, ε_min=0.05", 0.50),
    "S3_two_phase_T4": ScheduleConfig(
        "S3_two_phase_T4",
        "Two-phase: switch 25%, λ=6, ε_min=0.05", 0.25),
    "S4_two_phase_3T4": ScheduleConfig(
        "S4_two_phase_3T4",
        "Two-phase: switch 75%, λ=6, ε_min=0.05", 0.75),
    "S5_linear_continuous": ScheduleConfig(
        "S5_linear_continuous", "Linear anneal", None),
    "S6_tuned_two_phase_soft": ScheduleConfig(
        "S6_tuned_two_phase_soft",
        "Two-phase: switch 50%, λ=2 (softer), ε_min=0.05", 0.50,
        decay_lambda=2.0, eps_min=0.05),
    "S7_tuned_two_phase_epsmin": ScheduleConfig(
        "S7_tuned_two_phase_epsmin",
        "Two-phase: switch 50%, λ=6, ε_min=0.15", 0.50,
        decay_lambda=6.0, eps_min=0.15),
}


def get_schedule_params(name, progress):
    if name == "S0_pure_explore":
        return EPS_MAX, TEMP_MAX, PRIOR_MAX
    if name == "S1_pure_exploit":
        return EPS_MIN_DEFAULT, TEMP_MIN, PRIOR_MIN
    if name == "S5_linear_continuous":
        eps = EPS_MAX * (1.0 - progress) + EPS_MIN_DEFAULT * progress
        temp = max(TEMP_MIN, TEMP_MAX * (1.0 - progress))
        prior = PRIOR_MAX * (1.0 - progress)
        return eps, temp, prior
    cfg = SCHEDULES[name]
    if progress < cfg.t_switch:
        return EPS_MAX, TEMP_MAX, PRIOR_MAX
    tau = (progress - cfg.t_switch) / max(1e-9, 1.0 - cfg.t_switch)
    exp_val = float(np.exp(-cfg.decay_lambda * tau))
    eps   = cfg.eps_min + (EPS_MAX   - cfg.eps_min) * exp_val
    temp  = TEMP_MIN    + (TEMP_MAX  - TEMP_MIN)   * exp_val
    prior = PRIOR_MIN   + (PRIOR_MAX - PRIOR_MIN)  * exp_val
    return eps, temp, prior


# ===========================================================================
# RL loop (unchanged)
# ===========================================================================

def run_rl_with_schedule(schedule_name, seed_alignment, seqs,
                         run_seed, cfg, budget):
    seed_alignment = [s.upper() for s in seed_alignment]
    seqs = [s.upper() for s in seqs]
    if budget <= 0:
        return list(seed_alignment), {"n_mutations": 0}

    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    rng = np.random.default_rng(run_seed)

    try:
        seq_type = infer_sequence_type(seqs)
    except Exception:
        seq_type = "auto"

    policy = ColumnOperatorPolicy(feature_dim=10, hidden=192, n_operators=3)
    lr = max(1e-4, min(1e-2, float(getattr(cfg, "RL_LR", 0.005))))
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    baseline = 0.0

    current = list(seed_alignment)
    best = list(seed_alignment)
    best_sp = sum_of_pairs(seed_alignment)
    try:
        best_u = alignment_uncertainty(seed_alignment, sequence_type=seq_type)
    except Exception:
        best_u = 1.0

    n_mutations = 0
    episode_len = 50
    n_episodes = max(1, budget // episode_len)
    stall_counter = 0
    stall_threshold = max(300, budget // 25)

    for ep in range(n_episodes):
        progress = ep / max(1, n_episodes - 1)
        eps, temp, prior_alpha = get_schedule_params(schedule_name, progress)
        ep_log_probs, ep_rewards = [], []

        for _ in range(episode_len):
            if n_mutations >= budget:
                break
            feats, entropies = compute_column_features(current, True)
            feats_t = torch.tensor(feats, dtype=torch.float32)

            use_heuristic = rng.random() < eps
            if use_heuristic:
                w = np.array(entropies, dtype=float) + 1e-8
                w /= w.sum()
                col = int(rng.choice(len(entropies), p=w))
                op = int(rng.integers(0, 3))
                log_prob = None
            else:
                col, op, log_prob = policy.sample(
                    feats_t, temp,
                    entropy_prior=entropies,
                    prior_alpha=prior_alpha,
                )

            col_entropy_before = entropies[col]
            cand = apply_rl_mutation(current, col, op, rng)
            n_mutations += 1

            if cand == current:
                if log_prob is not None:
                    ep_log_probs.append(log_prob)
                    ep_rewards.append(-0.5)
                stall_counter += 1
                continue

            try:
                _validate_candidate(current, cand)
            except ValueError:
                if log_prob is not None:
                    ep_log_probs.append(log_prob)
                    ep_rewards.append(-0.5)
                stall_counter += 1
                continue

            sp_old = sum_of_pairs(current)
            sp_new = sum_of_pairs(cand)
            delta_sp = sp_new - sp_old
            try:
                u_old = alignment_uncertainty(current, sequence_type=seq_type)
                u_new = alignment_uncertainty(cand, sequence_type=seq_type)
                delta_u = u_old - u_new
            except Exception:
                delta_u = 0.0

            local_du = _local_entropy_change(current, cand, col, window=3)
            is_new_best = 1.0 if sp_new > best_sp else 0.0
            weighted = delta_sp * (1.0 + 3.5 * col_entropy_before)
            reward = (2.0 * weighted + 4.0 * delta_u
                      + 3.0 * local_du + 2.0 * is_new_best)
            reward = max(-10.0, min(10.0, reward))

            if log_prob is not None:
                ep_log_probs.append(log_prob)
                ep_rewards.append(reward)

            if sp_new >= sp_old:
                current = cand
                if sp_new > best_sp + 1.0:
                    best = list(current); best_sp = sp_new
                    best_u = u_new; stall_counter = 0
                elif sp_new > best_sp - 2.0 and u_new < best_u - 0.005:
                    best = list(current); best_sp = sp_new
                    best_u = u_new; stall_counter = 0
                else:
                    stall_counter += 1

            if stall_counter >= stall_threshold:
                current = list(best)
                stall_counter = 0

        if ep_log_probs:
            returns = np.zeros(len(ep_rewards))
            R = 0.0
            for k in range(len(ep_rewards) - 1, -1, -1):
                R = ep_rewards[k] + 0.95 * R
                returns[k] = R
            adv = torch.tensor(returns - baseline, dtype=torch.float32)
            loss = sum(-lp * a for lp, a in zip(ep_log_probs, adv))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            baseline = 0.9 * baseline + 0.1 * float(np.mean(returns))

    return best, {"n_mutations": n_mutations}


# ===========================================================================
# Reference loading
# ===========================================================================

def _read_fasta_fallback(path):
    seqs, name, parts = {}, None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(parts).upper()
                name = line[1:].split()[0] if line[1:].strip() else f"seq{len(seqs)}"
                parts = []
            else:
                parts.append(line.strip())
    if name is not None:
        seqs[name] = "".join(parts).upper()
    return seqs


def load_reference(ref_dir, dataset_name):
    candidates = [
        Path(ref_dir) / f"{dataset_name}.fasta",
        Path(ref_dir) / f"{dataset_name}.fa",
        Path(ref_dir) / f"{dataset_name}.fas",
        Path(ref_dir) / f"{dataset_name}.aln",
        Path(ref_dir) / f"{dataset_name}.afa",
        Path(ref_dir) / f"{dataset_name}.sto",
        Path(ref_dir) / dataset_name,
    ]
    for p in candidates:
        if p.exists():
            try:
                return _read_fasta_fallback(p)
            except Exception as e:
                print(f"    [WARN] reference read failed {p}: {e}")
    return None


def _extract_names_and_seqs(seqs):
    if isinstance(seqs, dict):
        return list(seqs.keys()), list(seqs.values())
    return [f"seq_{i}" for i in range(len(seqs))], list(seqs)


def _strip_gaps(s):
    return "".join(ch for ch in s.upper() if ch not in GAP_CHARS)


def align_to_reference(seq_names, seq_list, ref_dict):
    """Order reference rows to match seq_list. Verify ungapped identity."""
    if len(ref_dict) != len(seq_list):
        raise ValueError(
            f"reference has {len(ref_dict)} seqs, input has {len(seq_list)}")

    by_name = all(n in ref_dict for n in seq_names)
    if by_name:
        ref_aln = [ref_dict[n] for n in seq_names]
    else:
        print(f"    [INFO] name-based match failed; trying order-based")
        ref_aln = list(ref_dict.values())

    for i, (inp, ref) in enumerate(zip(seq_list, ref_aln)):
        if _strip_gaps(inp) != _strip_gaps(ref):
            raise ValueError(
                f"seq {i} ({seq_names[i]}) differs from reference "
                f"(input len={len(_strip_gaps(inp))}, "
                f"ref len={len(_strip_gaps(ref))})")

    ref_aln = [s.upper() for s in ref_aln]
    L = len(ref_aln[0])
    if any(len(s) != L for s in ref_aln):
        raise ValueError("reference rows have unequal length")
    return ref_aln


# ===========================================================================
# SPS / TC — FIXED
# ===========================================================================

def _to_array(aln):
    """Convert list of aligned strings to numpy int array (gap=-1, else residue_idx)."""
    n = len(aln)
    L = len(aln[0])
    arr = np.full((n, L), -1, dtype=np.int64)
    for i, s in enumerate(aln):
        ri = 0
        for col, ch in enumerate(s):
            if ch not in GAP_CHARS:
                arr[i, col] = ri
                ri += 1
    return arr


def precompute_reference(ref_aln):
    """Pre-compute reference pair sets once per dataset (fast SPS)."""
    n = len(ref_aln)
    ref = _to_array(ref_aln)
    pair_sets = {}   # (i,j) -> frozenset of (ri, rj) residue-index pairs
    for i in range(n):
        for j in range(i + 1, n):
            mask = (ref[i] >= 0) & (ref[j] >= 0)
            if mask.any():
                pair_sets[(i, j)] = frozenset(
                    zip(ref[i][mask].tolist(), ref[j][mask].tolist()))
    return ref, pair_sets


def compute_sps_fast(pred_aln, ref_pairs, n_seq):
    """BAliBASE-style Sum-of-Pairs score.
    Does NOT require equal column counts with reference.
    Requires only that each sequence has the same number of residues.
    """
    if len(pred_aln) != n_seq:
        raise ValueError(f"SPS: sequence count mismatch "
                         f"(pred={len(pred_aln)}, ref={n_seq})")

    pred = _to_array(pred_aln)

    # Verify residue count per sequence matches reference
    # (ref_pairs keys (i,j) implicitly encode this; check directly)
    for (i, j), ref_set in ref_pairs.items():
        p_i_count = int(pred[i].max()) + 1 if pred.shape[1] else 0
        p_j_count = int(pred[j].max()) + 1 if pred.shape[1] else 0
        # Count reference residues indirectly: pick from a ref sample
        # (ref_set size is not the residue count; use max of tuple)
        r_i_max = max((a for a, _ in ref_set), default=-1)
        r_j_max = max((b for _, b in ref_set), default=-1)
        if p_i_count < r_i_max + 1 or p_j_count < r_j_max + 1:
            raise ValueError(
                f"SPS: seq {i} or {j} has fewer residues than reference "
                f"(pred i={p_i_count}, ref i>={r_i_max + 1}; "
                f"pred j={p_j_count}, ref j>={r_j_max + 1})")

    total, count = 0.0, 0
    for (i, j), ref_set in ref_pairs.items():
        if not ref_set:
            continue
        mask = (pred[i] >= 0) & (pred[j] >= 0)
        pred_set = set(zip(pred[i][mask].tolist(), pred[j][mask].tolist()))
        total += len(ref_set & pred_set) / len(ref_set)
        count += 1
    return float(total / count) if count > 0 else 0.0


def compute_tc(pred_aln, ref_aln):
    """BAliBASE-style Total Column score.
    A non-trivial reference column is correct if all its residues fall in a
    single column of the predicted alignment.
    """
    n = len(ref_aln)
    if n != len(pred_aln):
        raise ValueError("TC: sequence count mismatch")
    n_cols = len(ref_aln[0])
    if any(len(s) != n_cols for s in ref_aln):
        raise ValueError("TC: reference rows unequal")
    if any(len(s) != len(pred_aln[0]) for s in pred_aln):
        raise ValueError("TC: predicted rows unequal")

    ref_ri = []
    for s in ref_aln:
        ri, d = 0, {}
        for col, ch in enumerate(s):
            if ch not in GAP_CHARS:
                d[col] = ri; ri += 1
        ref_ri.append(d)

    pred_col = []
    for s in pred_aln:
        ri, d = 0, {}
        for col, ch in enumerate(s):
            if ch not in GAP_CHARS:
                d[ri] = col; ri += 1
        pred_col.append(d)

    correct, total = 0, 0
    for col in range(n_cols):
        residues = [(si, ref_ri[si][col]) for si in range(n) if col in ref_ri[si]]
        if len(residues) < 2:
            continue
        total += 1
        pred_cols = {pred_col[si].get(ri, -1) for si, ri in residues}
        if len(pred_cols) == 1 and -1 not in pred_cols:
            correct += 1
    return float(correct / total) if total > 0 else 0.0


# ===========================================================================
# Statistics
# ===========================================================================

def bootstrap_ci(values, n_resamples=20000, alpha=0.05):
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(0)
    means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_resamples)
    ])
    return (float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def bh_correction(p_values, alpha=0.05):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([]), np.array([], dtype=bool)
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted_sorted = sorted_p * n / np.arange(1, n + 1)
    cummin = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    cummin = np.clip(cummin, 0.0, 1.0)
    adjusted = np.empty(n)
    adjusted[order] = cummin
    return adjusted, adjusted < alpha


# ===========================================================================
# Dataset runner
# ===========================================================================

def run_dataset_seeds(fasta_path, schedules, seeds, cfg, budget, output_dir):
    dataset_name = Path(fasta_path).stem
    (Path(output_dir) / "alignments" / dataset_name).mkdir(
        parents=True, exist_ok=True)

    seqs_raw = read_fasta(fasta_path)
    seq_names, seq_list = _extract_names_and_seqs(seqs_raw)
    if len(seq_list) < 2:
        return []

    try:
        seq_type = infer_sequence_type(seq_list)
    except Exception:
        seq_type = "auto"

    # --- Reference ---
    ref_dict = load_reference(REFERENCE_DIR, dataset_name)
    ref_aln = None
    ref_pairs = None
    ref_arr = None
    if ref_dict is not None:
        try:
            ref_aln = align_to_reference(seq_names, seq_list, ref_dict)
            ref_arr, ref_pairs = precompute_reference(ref_aln)
            print(f"  reference loaded: {len(ref_aln)} seqs, "
                  f"L={len(ref_aln[0])}, "
                  f"pairs={len(ref_pairs)}")
        except Exception as e:
            print(f"  [WARN] reference not usable: {e}")
            ref_aln = None
            ref_pairs = None
    if ref_aln is None:
        print(f"  [INFO] SPS/TC will be NaN for {dataset_name}")

    try:
        seed_aln = run_mafft(seq_list, cfg.MAFFT_CMD)
    except Exception as e:
        print(f"  MAFFT failed: {e}")
        return []
    if not seed_aln or len({len(s) for s in seed_aln}) != 1:
        return []

    n_seq = len(seq_list)

    def _ref_metrics(aln):
        if ref_aln is None or ref_pairs is None:
            return np.nan, np.nan
        sps = np.nan
        tc = np.nan
        try:
            sps = compute_sps_fast(aln, ref_pairs, n_seq)
        except Exception as e:
            print(f"    [WARN] SPS failed: {e}")
        try:
            tc = compute_tc(aln, ref_aln)
        except Exception as e:
            print(f"    [WARN] TC failed: {e}")
        return sps, tc

    base_m = compute_metrics(seed_aln, seq_type)
    base_sps, base_tc = _ref_metrics(seed_aln)
    rows = [{
        "dataset": dataset_name, "variant": "V0_seed", "seed": -1,
        "budget": budget, "n_seqs": n_seq,
        "SP": base_m["SP"], "CS": base_m["CS"], "U": base_m["U"],
        "AL": base_m["AL"], "SPS": base_sps, "TC": base_tc,
        "runtime_s": 0.0, "n_mutations": 0,
    }]

    for sname in schedules:
        for seed in seeds:
            print(f"  {sname} s={seed} ...", end=" ", flush=True)
            t0 = time.time()
            try:
                refined, info = run_rl_with_schedule(
                    sname, seed_aln, seq_list, seed, cfg, budget)
                runtime = time.time() - t0
                m = compute_metrics(refined, seq_type)
                sps, tc = _ref_metrics(refined)
                rows.append({
                    "dataset": dataset_name, "variant": sname, "seed": seed,
                    "budget": budget, "n_seqs": n_seq,
                    "SP": m["SP"], "CS": m["CS"], "U": m["U"], "AL": m["AL"],
                    "SPS": sps, "TC": tc,
                    "runtime_s": round(runtime, 1),
                    "n_mutations": info.get("n_mutations", 0),
                })
                print(f"SP={m['SP']:.1f} SPS={sps:.4f} TC={tc:.4f} "
                      f"t={runtime:.0f}s")
            except Exception as e:
                print(f"FAILED: {e}")
                traceback.print_exc()

    return rows


# ===========================================================================
# Statistics & tables
# ===========================================================================

def aggregate_stats(df):
    order = ["V0_seed"] + [v for v in SCHEDULES if v in df["variant"].unique()]
    rows = []
    for v in order:
        sub = df[df["variant"] == v]
        if sub.empty:
            continue
        row = {"variant": v, "n_runs": len(sub)}
        for metric in METRICS:
            vals = sub[metric].dropna().values
            if len(vals) == 0:
                for suf in ("mean", "std", "ci_lo", "ci_hi"):
                    row[f"{metric}_{suf}"] = np.nan
                continue
            row[f"{metric}_mean"] = round(float(vals.mean()), 4)
            row[f"{metric}_std"]  = round(
                float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
            lo, hi = bootstrap_ci(vals)
            row[f"{metric}_ci_lo"] = round(lo, 4)
            row[f"{metric}_ci_hi"] = round(hi, 4)
        rt = sub["runtime_s"].values
        row["runtime_mean"]  = round(float(rt.mean()), 1)
        row["runtime_std"]   = round(
            float(rt.std(ddof=1)) if len(rt) > 1 else 0.0, 1)
        row["runtime_total"] = round(float(rt.sum()), 1)
        row["mutations_mean"] = round(float(sub["n_mutations"].mean()), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def per_dataset_table(df, metric):
    sub = df[df["variant"] != "V0_seed"]
    tab = (sub.groupby(["dataset", "variant"])[metric]
           .mean().unstack().round(4))
    return tab


def head_to_head_multi(df, reference):
    from scipy.stats import wilcoxon
    out = []
    for metric in METRICS:
        per_ds = (df[df["variant"].isin(list(SCHEDULES) + [reference])]
                  .groupby(["dataset", "variant"])[metric]
                  .mean().unstack())
        if reference not in per_ds.columns:
            continue
        raw = []
        for v in per_ds.columns:
            if v == reference:
                continue
            common = per_ds[[reference, v]].dropna()
            if len(common) < 3:
                continue
            a = common[reference].values
            b = common[v].values
            diff = a - b
            try:
                _, p = wilcoxon(a, b)
            except Exception:
                p = np.nan
            d = (float(diff.mean() / diff.std(ddof=1))
                 if diff.std(ddof=1) > 0 else 0.0)
            raw.append({
                "metric": metric, "variant": v,
                "ref_mean": round(float(a.mean()), 4),
                "variant_mean": round(float(b.mean()), 4),
                "delta": round(float(diff.mean()), 4),
                "ref_wins": int((a > b).sum()),
                "variant_wins": int((a < b).sum()),
                "ties": int((a == b).sum()),
                "wilcoxon_p": float(p) if not np.isnan(p) else np.nan,
                "cohens_d": round(d, 3),
            })
        if raw:
            pvals = [r["wilcoxon_p"] for r in raw]
            valid = [(i, p) for i, p in enumerate(pvals) if not np.isnan(p)]
            if valid:
                idxs, ps = zip(*valid)
                adj, sig = bh_correction(ps, alpha=0.05)
                for i, ap, s in zip(idxs, adj, sig):
                    raw[i]["bh_adjusted_p"] = float(ap)
                    raw[i]["bh_significant"] = bool(s)
            for r in raw:
                r.setdefault("bh_adjusted_p", np.nan)
                r.setdefault("bh_significant", False)
            out.extend(raw)
    return pd.DataFrame(out)


# ===========================================================================
# Reporting
# ===========================================================================

def write_all_tables(agg, pds_sp, pds_sps, pds_tc, h2h_s0, h2h_s2, out):
    header = ["Variant", "n", "Runtime (s)"]
    for m in METRICS:
        header += [f"{m} mean", f"{m} ± std", f"{m} 95% CI"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for _, r in agg.iterrows():
        cells = [r["variant"], str(r["n_runs"]),
                 f"{r['runtime_mean']:.0f} ± {r['runtime_std']:.0f}"]
        for m in METRICS:
            cells += [f"{r[f'{m}_mean']:.4f}",
                      f"{r[f'{m}_std']:.4f}",
                      f"[{r[f'{m}_ci_lo']:.4f}, {r[f'{m}_ci_hi']:.4f}]"]
        lines.append("| " + " | ".join(cells) + " |")
    (out / "Table_A_aggregate.md").write_text("\n".join(lines), encoding="utf-8")

    (out / "Table_B_per_dataset_SP.md").write_text(
        pds_sp.to_markdown(), encoding="utf-8")
    (out / "Table_C_per_dataset_SPS.md").write_text(
        pds_sps.to_markdown(), encoding="utf-8")
    (out / "Table_D_per_dataset_TC.md").write_text(
        pds_tc.to_markdown(), encoding="utf-8")

    if not h2h_s0.empty:
        (out / "Table_E_vs_S0.md").write_text(
            h2h_s0.to_markdown(index=False), encoding="utf-8")
    if not h2h_s2.empty:
        (out / "Table_F_vs_S2.md").write_text(
            h2h_s2.to_markdown(index=False), encoding="utf-8")

    rt_lines = ["| Variant | Mean runtime (s) | Std (s) | Total (s) | Mean mutations |",
                "|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        rt_lines.append(
            f"| {r['variant']} | {r['runtime_mean']:.1f} | "
            f"{r['runtime_std']:.1f} | {r['runtime_total']:.1f} | "
            f"{r['mutations_mean']:.0f} |")
    (out / "Table_G_runtime.md").write_text(
        "\n".join(rt_lines), encoding="utf-8")


def make_figure(agg, out):
    variants = agg["variant"].tolist()
    x = np.arange(len(variants))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    def _bar(ax, metric, title, ylabel):
        m = agg[f"{metric}_mean"].values
        s = agg[f"{metric}_std"].values
        colors = ["gray" if v == "V0_seed" else
                  "steelblue" if v == "S0_pure_explore" else
                  "darkred" if v == "S2_two_phase_T2" else "lightgray"
                  for v in variants]
        ax.bar(x, m, yerr=s, color=colors, capsize=4, edgecolor="black")
        ax.set_xticks(x)
        ax.set_xticklabels([v.split("_")[0] for v in variants],
                           rotation=45, ha="right")
        ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="y", alpha=0.3)

    _bar(axes[0], "SP",  "SP (higher is better)",  "Mean SP ± std")
    _bar(axes[1], "SPS", "SPS vs reference (higher is better)", "Mean SPS ± std")
    _bar(axes[2], "TC",  "TC vs reference (higher is better)",  "Mean TC ± std")
    fig.suptitle("Schedule comparison with reference-based metrics "
                 "(5 seeds × 7 datasets)")
    fig.tight_layout()
    fig.savefig(out / "Figure_schedules.png", dpi=200)
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def main():
    input_path = Path(INPUT_DIR)
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    if not input_path.is_dir():
        print(f"[FATAL] input_dir not found: {input_path.resolve()}")
        return
    if not Path(REFERENCE_DIR).is_dir():
        print(f"[WARN] reference_dir not found: {REFERENCE_DIR} "
              f"→ SPS/TC will be NaN")

    datasets = list(DEFAULT_DATASETS)
    seeds = list(range(SEED_START, SEED_START + N_SEEDS))
    budget = BUDGET
    schedules = list(SCHEDULES.keys())
    if QUICK_MODE:
        datasets, seeds, budget = datasets[:3], seeds[:3], 5000
        schedules = ["S0_pure_explore", "S2_two_phase_T2",
                     "S6_tuned_two_phase_soft", "S7_tuned_two_phase_epsmin"]

    cfg = make_cfg(RANDOM_SEED=SEED_START)
    cfg.MAFFT_CMD = base_cfg.MAFFT_CMD

    print("=" * 72)
    print("  Schedule ablation with reference-based metrics (Reviewer 5)")
    print("=" * 72)
    print(f"  schedules : {schedules}")
    print(f"  seeds     : {seeds}")
    print(f"  budget    : {budget}")
    print(f"  datasets  : {len(datasets)}")
    print(f"  total runs: {len(datasets)*len(seeds)*len(schedules)}")
    print("=" * 72)

    all_rows, t_start = [], time.time()
    for ds in datasets:
        fasta = input_path / f"{ds}.fasta"
        if not fasta.exists():
            print(f"  [SKIP] {fasta} not found")
            continue
        print(f"\n[{ds}]")
        try:
            all_rows.extend(run_dataset_seeds(
                fasta, schedules, seeds, cfg, budget, out))
        except Exception:
            traceback.print_exc()
        if all_rows:
            pd.DataFrame(all_rows).to_csv(out / "results.csv", index=False)

    if not all_rows:
        print("[FATAL] no results")
        return

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "results.csv", index=False)

    agg     = aggregate_stats(df)
    pds_sp  = per_dataset_table(df, "SP")
    pds_sps = per_dataset_table(df, "SPS")
    pds_tc  = per_dataset_table(df, "TC")
    h2h_s0  = head_to_head_multi(df, "S0_pure_explore")
    h2h_s2  = head_to_head_multi(df, "S2_two_phase_T2")

    write_all_tables(agg, pds_sp, pds_sps, pds_tc, h2h_s0, h2h_s2, out)
    make_figure(agg, out)

    print("\n" + "=" * 72)
    print("  AGGREGATE")
    print("=" * 72)
    cols = ["variant", "n_runs", "SP_mean", "SPS_mean", "TC_mean",
            "CS_mean", "U_mean", "runtime_mean", "mutations_mean"]
    with pd.option_context("display.width", 200):
        print(agg[cols].to_string(index=False))

    for tag, h2h in [("vs S0_pure_explore", h2h_s0),
                     ("vs S2_two_phase_T2", h2h_s2)]:
        if h2h.empty:
            continue
        print(f"\n" + "=" * 72)
        print(f"  HEAD-TO-HEAD {tag} (BH-corrected)")
        print("=" * 72)
        with pd.option_context("display.width", 220):
            print(h2h.to_string(index=False))

    print(f"\n  Total time: {(time.time()-t_start)/3600:.2f} h")
    print(f"  Output: {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
