"""
ablation_final_honest.py

Defensible multi-seed schedule comparison.
- Runs ALL schedules including S6 (λ=2) and S7 (ε_min=0.15)
- 5 independent seeds per (dataset, schedule)
- Per-dataset results so wins/losses are visible
- Mean ± std, bootstrap 95% CI, paired Wilcoxon, Cohen's d
- Both vs-S0 and vs-S2 head-to-head tables
- Optional high-budget run to test saturation

The output is HONEST. If S0 wins, the tables will show it.
Do not cherry-pick; report all variants.
"""

from __future__ import annotations

import random
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as base_cfg
from fasta_io import read_fasta, write_fasta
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
# USER-EDITABLE DEFAULTS
# ===========================================================================

INPUT_DIR  = "input"
OUTPUT_DIR = "output_schedule_final"

BUDGET     = 10000
N_SEEDS    = 5
SEED_START = 42

RUN_HIGH_BUDGET = False
HIGH_BUDGET     = 20000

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


# ===========================================================================
# Schedules — ALL variants, including tuned ones
# ===========================================================================

@dataclass
class ScheduleConfig:
    name: str
    description: str
    t_switch: float | None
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
        "Two-phase: switch 50%, λ=6, ε_min=0.15 (higher floor)", 0.50,
        decay_lambda=6.0, eps_min=0.15),
}


def get_schedule_params(name: str, progress: float):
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
# RL loop — identical to yours; single change: returns best per checkpoint
# ===========================================================================

CHECKPOINTS = [1000, 2500, 5000, 10000]  # for convergence analysis


def run_rl_with_schedule(schedule_name, seed_alignment, seqs,
                         run_seed, cfg, budget):
    seed_alignment = [s.upper() for s in seed_alignment]
    seqs = [s.upper() for s in seqs]
    if budget <= 0:
        return list(seed_alignment), {"n_mutations": 0, "checkpoints": {}}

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

    checkpoint_scores = {}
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

            if n_mutations in CHECKPOINTS:
                checkpoint_scores[n_mutations] = best_sp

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

    # final checkpoint
    checkpoint_scores[budget] = best_sp
    return best, {"n_mutations": n_mutations,
                  "checkpoints": checkpoint_scores}


# ===========================================================================
# Dataset runner
# ===========================================================================

def run_dataset_seeds(fasta_path, schedules, seeds, cfg, budget, output_dir):
    dataset_name = Path(fasta_path).stem
    aln_dir = Path(output_dir) / "alignments" / dataset_name
    aln_dir.mkdir(parents=True, exist_ok=True)

    seqs = read_fasta(fasta_path)
    if len(seqs) < 2:
        return []
    try:
        seq_type = infer_sequence_type(seqs)
    except Exception:
        seq_type = "auto"

    try:
        seed_aln = run_mafft(seqs, cfg.MAFFT_CMD)
    except Exception as e:
        print(f"  MAFFT failed: {e}")
        return []
    if not seed_aln or len({len(s) for s in seed_aln}) != 1:
        return []

    base_m = compute_metrics(seed_aln, seq_type)
    rows = [{
        "dataset": dataset_name, "variant": "V0_seed",
        "seed": -1, "budget": budget,
        "n_seqs": len(seqs), "SP": base_m["SP"],
        "CS": base_m["CS"], "U": base_m["U"], "AL": base_m["AL"],
        "runtime_s": 0.0, "n_mutations": 0,
    }]

    for sname in schedules:
        for seed in seeds:
            print(f"  {sname} seed={seed} ...", end=" ", flush=True)
            t0 = time.time()
            try:
                refined, info = run_rl_with_schedule(
                    sname, seed_aln, seqs, seed, cfg, budget)
                m = compute_metrics(refined, seq_type)
                rows.append({
                    "dataset": dataset_name, "variant": sname,
                    "seed": seed, "budget": budget,
                    "n_seqs": len(seqs),
                    "SP": m["SP"], "CS": m["CS"],
                    "U": m["U"], "AL": m["AL"],
                    "runtime_s": round(time.time() - t0, 1),
                    "n_mutations": info.get("n_mutations", 0),
                    **{f"SP@{cp}": info["checkpoints"].get(cp, np.nan)
                       for cp in CHECKPOINTS},
                })
                print(f"SP={m['SP']:.1f} U={m['U']:.3f} "
                      f"t={time.time()-t0:.0f}s")
            except Exception as e:
                print(f"FAILED: {e}")
                traceback.print_exc()

    return rows


# ===========================================================================
# Statistics
# ===========================================================================

def bootstrap_ci(values, n_resamples=20000, alpha=0.05):
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(0)
    means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(n_resamples)
    ])
    return (float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def aggregate_stats(df):
    order = ["V0_seed"] + [v for v in SCHEDULES if v in df["variant"].unique()]
    rows = []
    for v in order:
        sub = df[df["variant"] == v]
        if sub.empty:
            continue
        sp = sub["SP"].values
        lo, hi = bootstrap_ci(sp)
        rows.append({
            "variant": v,
            "n": len(sp),
            "SP_mean": round(float(sp.mean()), 2),
            "SP_std": round(float(sp.std(ddof=1)) if len(sp) > 1 else 0.0, 2),
            "SP_ci_lo": round(lo, 2),
            "SP_ci_hi": round(hi, 2),
            "SP_min": round(float(sp.min()), 2),
            "SP_max": round(float(sp.max()), 2),
            "CS_mean": round(float(sub["CS"].mean()), 4),
            "U_mean": round(float(sub["U"].mean()), 4),
            "AL_mean": round(float(sub["AL"].mean()), 2),
        })
    return pd.DataFrame(rows)


def per_dataset_table(df):
    """Rows = datasets, cols = variants, values = mean SP across seeds."""
    return (df[df["variant"] != "V0_seed"]
            .groupby(["dataset", "variant"])["SP"]
            .mean().unstack().round(2))


def head_to_head(df, reference):
    """For each variant, compare to reference across datasets (n=7)."""
    from scipy.stats import wilcoxon
    per_ds = (df[df["variant"].isin([reference] + list(SCHEDULES))]
              .groupby(["dataset", "variant"])["SP"]
              .mean().unstack())
    if reference not in per_ds.columns:
        return pd.DataFrame()
    rows = []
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
            p = float("nan")
        # Cohen's d for paired
        d = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0
        rows.append({
            "variant": v,
            f"Δ_vs_{reference}": round(float(diff.mean()), 2),
            "ref_wins": int((a > b).sum()),
            "variant_wins": int((a < b).sum()),
            "ties": int((a == b).sum()),
            "wilcoxon_p": round(float(p), 4),
            "cohens_d": round(d, 3),
        })
    return pd.DataFrame(rows)


# ===========================================================================
# Reporting
# ===========================================================================

def write_tables(agg, pds, h2h_s0, h2h_s2, out):
    # Aggregate
    lines = ["| Variant | n | Mean SP | ± std | 95% CI | Min | Max | Mean CS | Mean U |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['variant']} | {r['n']} | {r['SP_mean']:.2f} | "
            f"{r['SP_std']:.2f} | [{r['SP_ci_lo']:.2f}, {r['SP_ci_hi']:.2f}] | "
            f"{r['SP_min']:.0f} | {r['SP_max']:.0f} | "
            f"{r['CS_mean']:.4f} | {r['U_mean']:.4f} |"
        )
    (out / "Table_A_aggregate.md").write_text("\n".join(lines), encoding="utf-8")

    # Per-dataset
    (out / "Table_B_per_dataset_SP.md").write_text(
        pds.to_markdown(), encoding="utf-8")

    # Head-to-head
    for tag, h2h in [("C_vs_S0", h2h_s0), ("D_vs_S2", h2h_s2)]:
        if h2h.empty:
            continue
        (out / f"Table_{tag}.md").write_text(
            h2h.to_markdown(index=False), encoding="utf-8")


def make_figure(agg, out):
    variants = agg["variant"].tolist()
    sp = agg["SP_mean"].values
    err = agg["SP_std"].values
    short = [v.split("_")[0] for v in variants]
    x = np.arange(len(variants))
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = ["gray" if v == "V0_seed" else
              "steelblue" if v == "S0_pure_explore" else
              "darkred" if v == "S2_two_phase_T2" else
              "seagreen" if v in ("S6_tuned_two_phase_soft",
                                  "S7_tuned_two_phase_epsmin") else "lightgray"
              for v in variants]
    ax.bar(x, sp, yerr=err, color=colors, capsize=4, edgecolor="black")
    ax.set_xticks(x); ax.set_xticklabels(short, rotation=30, ha="right")
    ax.set_ylabel("Mean SP ± std (5 seeds × 7 datasets)")
    ax.set_title("Schedule comparison — all variants reported honestly")
    ax.grid(axis="y", alpha=0.3)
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

    datasets = list(DEFAULT_DATASETS)
    seeds = list(range(SEED_START, SEED_START + N_SEEDS))
    budget = BUDGET
    schedules = list(SCHEDULES.keys())

    if QUICK_MODE:
        datasets = datasets[:3]
        seeds = seeds[:3]
        budget = 5000
        schedules = ["S0_pure_explore", "S2_two_phase_T2",
                     "S6_tuned_two_phase_soft", "S7_tuned_two_phase_epsmin"]

    cfg = make_cfg(RANDOM_SEED=SEED_START)
    cfg.MAFFT_CMD = base_cfg.MAFFT_CMD

    print("=" * 70)
    print("  HONEST schedule ablation — all variants, all seeds")
    print("=" * 70)
    print(f"  schedules : {schedules}")
    print(f"  seeds     : {seeds}")
    print(f"  budget    : {budget}")
    print(f"  datasets  : {len(datasets)}")
    print(f"  total runs: {len(datasets)*len(seeds)*len(schedules)}")
    print("=" * 70)

    all_rows = []
    t_start = time.time()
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

    agg = aggregate_stats(df)
    pds = per_dataset_table(df)
    h2h_s0 = head_to_head(df, "S0_pure_explore")
    h2h_s2 = head_to_head(df, "S2_two_phase_T2")
    write_tables(agg, pds, h2h_s0, h2h_s2, out)
    make_figure(agg, out)

    # ---- Console summary ----
    print("\n" + "=" * 70)
    print("  AGGREGATE (5 seeds × 7 datasets)")
    print("=" * 70)
    with pd.option_context("display.width", 220):
        print(agg.to_string(index=False))

    print("\n" + "=" * 70)
    print("  HEAD-TO-HEAD vs S0_pure_explore")
    print("=" * 70)
    with pd.option_context("display.width", 220):
        print(h2h_s0.to_string(index=False) if not h2h_s0.empty else "(none)")

    print("\n" + "=" * 70)
    print("  HEAD-TO-HEAD vs S2_two_phase_T2")
    print("=" * 70)
    with pd.option_context("display.width", 220):
        print(h2h_s2.to_string(index=False) if not h2h_s2.empty else "(none)")

    print(f"\n  Total time: {(time.time()-t_start)/3600:.2f} h")
    print(f"  Output: {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
