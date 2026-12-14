# -*- coding: utf-8 -*-
"""
R1-2.py
UARL-Align — targeted analysis for Reviewer 1, Comment 2.

This script follows the available ablation.py implementation:
  * ColumnOperatorPolicy (10 column features; 3 mutation operators)
  * epsilon exploration, temperature schedule, entropy curriculum prior
  * reward = 2*weighted_delta_SP + 4*delta_U + 3*local_delta_U
            + 2*new_best, clipped to [-10, 10]
  * original RL acceptance: SP_new >= SP_old
  * U-aware best-alignment tracking

IMPORTANT:
The available RL implementation does NOT pass alpha/beta/gamma sampled
weights into this policy or its SP-only acceptance test. Therefore this
script does not pretend that Table 29 weights are used by the original
RL loop. It separately evaluates their counterfactual effect on candidate
ranking/acceptance, and compares alternative acceptance rules in an
otherwise closely matched RL loop.

Run from the UARL-Align project directory:
    python R1-2.py
    python R1-2.py --quick
    python R1-2.py --datasets 1tgxA_ref1,1fjlA_ref1 --budget 1000 --seeds 3

Expected project modules:
    config.py, fasta_io.py, mafft_seed.py, scoring.py, uncertainty.py,
    ablation.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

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
    compute_metrics,
    find_fasta_files,
)

DEFAULT_DATASETS = [
    "1aboA_ref1", "1fjlA_ref1", "1hfh_ref1",
    "1idy_ref1", "1pfc_ref1", "1tgxA_ref1",
]
TABLE29_WEIGHTS = {
    # Normalized shares reported in Table 29; these are the relative
    # proportions appropriate for comparing weighted objective terms.
    "table29_explore": (0.333530, 0.332572, 0.333898),
    "table29_exploit": (0.332642, 0.331684, 0.335674),
    "balanced": (1.0/3.0, 1.0/3.0, 1.0/3.0),
}
N_CANDIDATES = 500
EPS = 1e-12


def log(msg):
    print(msg, flush=True)


def stable_seed(*parts):
    s = "|".join(map(str, parts)).encode("utf-8")
    return int(hashlib.sha256(s).hexdigest()[:8], 16) % (2**31 - 1)


def gap_ratio(aln):
    if not aln or not aln[0]:
        return 0.0
    return sum(x.count("-") for x in aln) / float(len(aln) * len(aln[0]))


def objective(sp, entropy, gap, weights):
    """Counterfactual EO score: maximize SP, minimize entropy and gaps."""
    a, b, g = weights
    return a * sp - b * entropy - g * gap


def load_sequences(path):
    seqs = [str(s).upper() for s in read_fasta(str(path))]
    try:
        seq_type = infer_sequence_type(seqs)
    except Exception:
        seq_type = "auto"
    return seqs, seq_type


def make_seed(seqs, cfg):
    try:
        aln = run_mafft(seqs, cfg.MAFFT_CMD)
        if not aln or len({len(x) for x in aln}) != 1:
            return None
        return [str(x).upper() for x in aln]
    except Exception as exc:
        log("    MAFFT failed: {}".format(exc))
        return None


def metrics(aln, seq_type):
    return {
        "SP": float(sum_of_pairs(aln)),
        "U": float(alignment_uncertainty(aln, sequence_type=seq_type)),
        "gap_ratio": float(gap_ratio(aln)),
        "CS": float(compute_metrics(aln, seq_type).get("CS", np.nan)),
        "AL": int(len(aln[0])) if aln else 0,
    }


def generate_candidate_pool(seed_aln, seq_type, n_candidates, seed):
    """Generate single-mutation candidates from one common MAFFT parent."""
    rng = np.random.default_rng(seed)
    parent = metrics(seed_aln, seq_type)
    rows, attempts = [], 0
    max_attempts = max(20, n_candidates * 15)
    L = len(seed_aln[0])

    while len(rows) < n_candidates and attempts < max_attempts:
        attempts += 1
        col = int(rng.integers(0, L))
        op = int(rng.integers(0, 3))
        cand = apply_rl_mutation(seed_aln, col, op, rng)
        if cand == seed_aln:
            continue
        try:
            _validate_candidate(seed_aln, cand)
            m = metrics(cand, seq_type)
        except Exception:
            continue
        rows.append({
            "candidate_id": len(rows),
            "column": col,
            "operator": op,
            "SP": m["SP"], "U": m["U"], "gap_ratio": m["gap_ratio"],
            "delta_SP": m["SP"] - parent["SP"],
            "delta_U": parent["U"] - m["U"],
            "delta_gap": parent["gap_ratio"] - m["gap_ratio"],
            "parent_SP": parent["SP"],
            "parent_U": parent["U"],
            "parent_gap_ratio": parent["gap_ratio"],
        })
    return pd.DataFrame(rows), parent, attempts


def scale_analysis(pool, dataset):
    out = {"dataset": dataset, "n_candidates": len(pool)}
    for col, prefix in [("SP", "SP"), ("U", "U"), ("gap_ratio", "gap")]:
        x = pool[col].astype(float).to_numpy()
        out[prefix + "_mean"] = float(np.mean(x))
        out[prefix + "_std"] = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
        out[prefix + "_min"] = float(np.min(x))
        out[prefix + "_max"] = float(np.max(x))
    # Standard-deviation ratios are descriptive only; they are not by
    # themselves proof of dominance in the combined objective.
    out["std_ratio_SP_to_U"] = out["SP_std"] / max(out["U_std"], EPS)
    out["std_ratio_SP_to_gap"] = out["SP_std"] / max(out["gap_std"], EPS)
    return out


def variance_attribution(pool, weights):
    """Covariance-aware attribution: sum_i Cov(term_i,total)/Var(total)=1."""
    a, b, g = weights
    terms = np.column_stack((
        a * pool["SP"].to_numpy(float),
        -b * pool["U"].to_numpy(float),
        -g * pool["gap_ratio"].to_numpy(float),
    ))
    total = terms.sum(axis=1)
    vtotal = float(np.var(total, ddof=1)) if len(total) > 1 else 0.0
    if vtotal <= EPS:
        shares = [np.nan, np.nan, np.nan]
    else:
        shares = [
            float(np.cov(terms[:, i], total, ddof=1)[0, 1] / vtotal)
            for i in range(3)
        ]
    return {
        "weight_alpha": a, "weight_beta": b, "weight_gamma": g,
        "covariance_share_SP": shares[0],
        "covariance_share_U": shares[1],
        "covariance_share_gap": shares[2],
        "fitness_std": float(np.std(total, ddof=1)) if len(total) > 1 else 0.0,
    }


def ranking_and_decisions(pool, dataset):
    """Rank candidates; acceptance is against the SAME parent alignment."""
    rows = []
    sp = pool["SP"].to_numpy(float)
    u = pool["U"].to_numpy(float)
    gap = pool["gap_ratio"].to_numpy(float)
    parent_sp = float(pool["parent_SP"].iloc[0])
    parent_u = float(pool["parent_U"].iloc[0])
    parent_gap = float(pool["parent_gap_ratio"].iloc[0])

    ref_scores = objective(sp, u, gap, TABLE29_WEIGHTS["balanced"])
    ref_order = np.argsort(-ref_scores)
    ref_accept = objective(sp, u, gap, TABLE29_WEIGHTS["balanced"]) >= objective(
        parent_sp, parent_u, parent_gap, TABLE29_WEIGHTS["balanced"])

    for name, w in TABLE29_WEIGHTS.items():
        scores = objective(sp, u, gap, w)
        order = np.argsort(-scores)
        tau = kendalltau(ref_scores, scores).statistic
        rho = spearmanr(ref_scores, scores).statistic
        accept = scores >= objective(parent_sp, parent_u, parent_gap, w)
        rows.append({
            "dataset": dataset, "weight_scheme": name,
            "alpha": w[0], "beta": w[1], "gamma": w[2],
            "kendall_tau_vs_balanced": float(tau) if np.isfinite(tau) else np.nan,
            "spearman_rho_vs_balanced": float(rho) if np.isfinite(rho) else np.nan,
            "top1_same_as_balanced": bool(order[0] == ref_order[0]),
            "acceptance_rate_vs_parent": float(np.mean(accept)),
            "acceptance_agreement_vs_balanced": float(np.mean(accept == ref_accept)),
            "accepted_candidate_count": int(np.sum(accept)),
        })
    return rows


def run_rl(seed_aln, seqs, seq_type, run_seed, cfg, budget,
           acceptance_mode="sp_only", reward_scale=(2.0, 4.0, 3.0, 2.0),
           trace_path=None):
    """
    Closely mirrors ablation.py's RL training loop.
    acceptance_mode:
      sp_only       = original available RL acceptance
      none          = accept every valid mutation
      table29_explore / table29_exploit = counterfactual weighted EO
    """
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    rng = np.random.default_rng(run_seed)

    policy = ColumnOperatorPolicy(feature_dim=10, hidden=192, n_operators=3)
    lr = float(getattr(cfg, "RL_LR", 0.005))
    lr = max(1e-4, min(1e-2, lr))
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    baseline = 0.0

    current = list(seed_aln)
    best = list(seed_aln)
    best_m = metrics(best, seq_type)
    best_sp, best_u = best_m["SP"], best_m["U"]

    n_mutations = n_accepts = n_valid = n_policy_updates = 0
    trace = []
    episode_len = 50
    n_episodes = max(1, int(math.ceil(budget / float(episode_len))))
    c_sp, c_u, c_local, c_best = reward_scale

    for ep in range(n_episodes):
        if n_mutations >= budget:
            break
        progress = ep / max(1, n_episodes - 1)
        epsilon = 0.7 * (1.0 - progress) + 0.05 * progress
        temperature = max(0.3, 1.5 * (1.0 - progress))
        prior_alpha = 2.5 * (1.0 - progress)
        ep_log_probs, ep_rewards = [], []

        for _ in range(episode_len):
            if n_mutations >= budget:
                break
            feats, entropies = compute_column_features(current, True)
            feats_t = torch.tensor(feats, dtype=torch.float32)

            if rng.random() < epsilon:
                p = np.asarray(entropies, dtype=float) + 1e-8
                p /= p.sum()
                col = int(rng.choice(len(entropies), p=p))
                op = int(rng.integers(0, 3))
                log_prob = None
            else:
                col, op, log_prob = policy.sample(
                    feats_t, temperature,
                    entropy_prior=entropies, prior_alpha=prior_alpha)

            col_entropy = float(entropies[col])
            cand = apply_rl_mutation(current, col, op, rng)
            n_mutations += 1

            if cand == current:
                if log_prob is not None:
                    ep_log_probs.append(log_prob); ep_rewards.append(-0.5)
                continue
            try:
                _validate_candidate(current, cand)
            except ValueError:
                if log_prob is not None:
                    ep_log_probs.append(log_prob); ep_rewards.append(-0.5)
                continue

            n_valid += 1
            old = metrics(current, seq_type)
            new = metrics(cand, seq_type)
            delta_sp = new["SP"] - old["SP"]
            delta_u = old["U"] - new["U"]
            local_du = _local_entropy_change(current, cand, col, window=3)
            is_new_best = 1.0 if new["SP"] > best_sp else 0.0

            weighted_dsp = delta_sp * (1.0 + 3.5 * col_entropy)
            reward = (c_sp * weighted_dsp + c_u * delta_u
                      + c_local * local_du + c_best * is_new_best)
            reward = float(np.clip(reward, -10.0, 10.0))

            if log_prob is not None:
                ep_log_probs.append(log_prob); ep_rewards.append(reward)

            if acceptance_mode == "none":
                accept = True
            elif acceptance_mode == "sp_only":
                accept = new["SP"] >= old["SP"]
            else:
                w = TABLE29_WEIGHTS[acceptance_mode]
                accept = objective(new["SP"], new["U"], new["gap_ratio"], w) >= objective(
                    old["SP"], old["U"], old["gap_ratio"], w)

            trace.append({
                "episode": ep, "mutation": n_mutations,
                "column": col, "operator": op,
                "SP_old": old["SP"], "SP_new": new["SP"],
                "U_old": old["U"], "U_new": new["U"],
                "gap_old": old["gap_ratio"], "gap_new": new["gap_ratio"],
                "delta_SP": delta_sp, "delta_U": delta_u,
                "local_delta_U": local_du, "column_entropy": col_entropy,
                "reward": reward, "acceptance_mode": acceptance_mode,
                "accepted": bool(accept),
            })

            if accept:
                n_accepts += 1
                current = cand
                if new["SP"] > best_sp + 1.0:
                    best, best_sp, best_u = list(current), new["SP"], new["U"]
                elif new["SP"] > best_sp - 2.0 and new["U"] < best_u - 0.005:
                    best, best_sp, best_u = list(current), new["SP"], new["U"]

        if ep_log_probs:
            returns = np.zeros(len(ep_rewards), dtype=float)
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
            n_policy_updates += 1

    if trace_path:
        pd.DataFrame(trace).to_csv(trace_path, index=False)
    final_m = metrics(best, seq_type)
    return best, {
        "n_mutations": n_mutations, "n_valid": n_valid,
        "n_accepts": n_accepts, "n_policy_updates": n_policy_updates,
        "final_SP": final_m["SP"], "final_CS": final_m["CS"],
        "final_U": final_m["U"], "final_gap_ratio": final_m["gap_ratio"],
        "final_AL": final_m["AL"],
    }


def dataframe_markdown(df):
    """Small Markdown-table writer; avoids requiring the tabulate package."""
    if df is None or df.empty:
        return "No data."
    cols = list(df.columns)
    def fmt(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (float, np.floating)):
            return "{:.6g}".format(float(v))
        return str(v).replace("|", "\\|")
    rows = ["| " + " | ".join(map(str, cols)) + " |",
            "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    return "\n".join(rows)


def write_report(out_dir, scale_df, attrib_df, rank_df, rl_df, weight_source):
    lines = [
        "# R1-2 — UARL-Align analysis",
        "",
        "This report separates (i) counterfactual sensitivity of a weighted "
        "SP–entropy–gap score from (ii) the RL implementation reproduced "
        "from the available `ablation.py` source.",
        "",
        "## Provenance and interpretation",
        "",
        "- The available RL policy selects a column and one of three mutation "
        "operators from ten per-column features.",
        "- Its reward combines entropy-weighted ΔSP, global ΔU, local ΔU, "
        "and a new-best bonus.",
        "- Its original acceptance rule is `SP_new >= SP_old`.",
        "- The available code does not show the Table 29 α/β/γ values being "
        "passed into the RL policy or this original acceptance rule.",
        "- Consequently, the Table 29 weighted-score tests below are "
        "counterfactual diagnostics, not proof that learned scalar weights "
        "drive the original RL decisions.",
        "",
        "## Table 29 values used",
        "",
        f"Weight source: {weight_source}. Normalized shares were used as "
        "relative proportions in the counterfactual score.",
        "",
        "| Phase | α share | β share | γ share |",
        "|---|---:|---:|---:|",
        "| Explore | 0.333530 | 0.332572 | 0.333898 |",
        "| Exploit | 0.332642 | 0.331684 | 0.335674 |",
        "",
        "## A. Candidate metric scales",
        "",
        dataframe_markdown(scale_df),
        "",
        "The standard-deviation ratios are descriptive. They do not alone "
        "establish objective dominance; the covariance-aware attribution and "
        "ranking/decision comparisons are more directly relevant.",
        "",
        "## B. Covariance-aware fitness attribution",
        "",
        dataframe_markdown(attrib_df),
        "",
        "Attribution values are Cov(component, total fitness) / Var(total "
        "fitness); they sum to approximately one when total variance is "
        "non-zero. Negative values are possible when components oppose the "
        "combined score.",
        "",
        "## C. Counterfactual ranking and parent-relative acceptance",
        "",
        dataframe_markdown(rank_df),
        "",
        "Each candidate is compared with the same MAFFT parent alignment. "
        "Acceptance is not approximated using a candidate-pool median. "
        "The pool consists of single-step mutations from the seed and is "
        "not the same as the sequence of candidates encountered during RL.",
        "",
        "## D. RL acceptance-rule comparison",
        "",
        dataframe_markdown(rl_df) if not rl_df.empty else "RL skipped.",
        "",
        "The `sp_only` condition reproduces the available RL acceptance rule. "
        "The Table 29 conditions are counterfactual variants that keep the "
        "policy/reward structure approximately fixed while changing acceptance. "
        "They should not be described as the original learned-weight mechanism.",
        "",
        "## Recommended interpretation",
        "",
        "The available implementation supports attributing the adaptive "
        "behavior primarily to the learned column/operator policy, entropy-"
        "guided exploration/curriculum, and the multi-component learning "
        "reward. It does not currently support the stronger claim that the "
        "three Table 29 scalar weights directly control RL candidate ranking "
        "or acceptance. If the manuscript describes those values as learned "
        "weights in the RL acceptance function, that description should be "
        "checked or qualified against the exact implementation.",
        "",
    ]
    (out_dir / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="R1-2 reviewer analysis")
    ap.add_argument("--input_dir", default="input")
    ap.add_argument("--output_dir", default="R1-2")
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    ap.add_argument("--candidates", type=int, default=N_CANDIDATES)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_rl_datasets", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip_rl", action="store_true")
    args = ap.parse_args()

    if args.quick:
        args.datasets = ",".join(DEFAULT_DATASETS[:2])
        args.candidates = 100
        args.budget = 300
        args.seeds = 1
        args.n_rl_datasets = 1

    inp = Path(args.input_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not inp.is_dir():
        sys.exit("Input directory not found: {}".format(inp.resolve()))

    files = find_fasta_files(str(inp))
    by_stem = {Path(x).stem: Path(x) for x in files}
    requested = [x.strip() for x in args.datasets.split(",") if x.strip()]
    datasets = [x for x in requested if x in by_stem]
    missing = [x for x in requested if x not in by_stem]
    if missing:
        log("[WARN] Missing datasets: {}".format(", ".join(missing)))
    if not datasets:
        sys.exit("No requested datasets were found in {}".format(inp.resolve()))

    cfg = make_cfg(RANDOM_SEED=args.seed)
    scale_rows, attrib_rows, rank_rows, rl_rows = [], [], [], []
    start = time.time()

    log("=" * 72)
    log("R1-2 — UARL-Align / Reviewer 1, Comment 2")
    log("Datasets: {}".format(datasets))
    log("Candidates/dataset: {}; RL budget: {}; seeds: {}".format(
        args.candidates, args.budget, args.seeds))
    log("Output: {}".format(out.resolve()))
    log("=" * 72)

    # A–C: common-parent candidate pool analyses
    for ds in datasets:
        log("\n[Candidate diagnostics] {}".format(ds))
        seqs, seq_type = load_sequences(by_stem[ds])
        seed_aln = make_seed(seqs, cfg)
        if seed_aln is None:
            log("  skipped: no valid MAFFT seed")
            continue
        pool, parent, attempts = generate_candidate_pool(
            seed_aln, seq_type, args.candidates, stable_seed(args.seed, ds, "pool"))
        if pool.empty:
            log("  skipped: no valid candidates")
            continue
        pool.to_csv(out / ("{}_candidate_pool.csv".format(ds)), index=False)

        scale_rows.append(scale_analysis(pool, ds))
        for phase, weights in TABLE29_WEIGHTS.items():
            if phase == "balanced":
                continue
            row = variance_attribution(pool, weights)
            row["dataset"] = ds
            row["phase"] = phase
            attrib_rows.append(row)
        rank_rows.extend(ranking_and_decisions(pool, ds))
        log("  valid candidates: {} (attempts: {}) | parent SP={:.3f}".format(
            len(pool), attempts, parent["SP"]))

    scale_df = pd.DataFrame(scale_rows)
    attrib_df = pd.DataFrame(attrib_rows)
    rank_df = pd.DataFrame(rank_rows)
    scale_df.to_csv(out / "A_scale_analysis.csv", index=False)
    attrib_df.to_csv(out / "B_covariance_attribution.csv", index=False)
    rank_df.to_csv(out / "C_ranking_acceptance_sensitivity.csv", index=False)

    # D: RL trajectory and acceptance comparison on a limited subset.
    if not args.skip_rl:
        rl_datasets = datasets[:max(1, args.n_rl_datasets)]
        modes = ["sp_only", "none", "table29_explore", "table29_exploit"]
        for ds in rl_datasets:
            log("\n[RL trajectory experiments] {}".format(ds))
            seqs, seq_type = load_sequences(by_stem[ds])
            seed_aln = make_seed(seqs, cfg)
            if seed_aln is None:
                continue
            seed_m = metrics(seed_aln, seq_type)
            for mode in modes:
                for rep in range(args.seeds):
                    run_seed = stable_seed(args.seed, ds, mode, rep)
                    trace_file = out / "{}_{}_seed{}_trace.csv".format(ds, mode, rep + 1)
                    log("  {} | seed {}/{}".format(mode, rep + 1, args.seeds))
                    try:
                        _, info = run_rl(
                            seed_aln, seqs, seq_type, run_seed, cfg,
                            args.budget, acceptance_mode=mode,
                            trace_path=trace_file)
                        row = {
                            "dataset": ds, "mode": mode, "replicate": rep + 1,
                            "seed_SP": seed_m["SP"], "seed_U": seed_m["U"],
                            "seed_gap_ratio": seed_m["gap_ratio"],
                            "delta_SP_vs_seed": info["final_SP"] - seed_m["SP"],
                        }
                        row.update(info)
                        rl_rows.append(row)
                    except Exception as exc:
                        log("    FAILED: {}: {}".format(type(exc).__name__, exc))
                        traceback.print_exc()

    rl_df = pd.DataFrame(rl_rows)
    rl_df.to_csv(out / "D_RL_acceptance_comparison.csv", index=False)

    # Compact per-mode means, retaining the replicate-level raw table above.
    if not rl_df.empty:
        summary = (rl_df.groupby("mode")
                   .agg(n=("final_SP", "count"),
                        SP_mean=("final_SP", "mean"),
                        SP_sd=("final_SP", "std"),
                        CS_mean=("final_CS", "mean"),
                        U_mean=("final_U", "mean"),
                        accepts_mean=("n_accepts", "mean"),
                        valid_mean=("n_valid", "mean"))
                   .reset_index())
        summary.to_csv(out / "D_RL_acceptance_summary.csv", index=False)

    write_report(out, scale_df, attrib_df, rank_df, rl_df,
                 "Table 29 normalized shares supplied in the manuscript")
    log("\nFinished in {:.1f} minutes.".format((time.time() - start) / 60.0))
    log("All outputs: {}".format(out.resolve()))


if __name__ == "__main__":
    main()
