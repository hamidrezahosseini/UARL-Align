"""
ablation_weights.py  --  weights-in-the-loop experiment
(Reviewer #1, Comment 2: do the learned weights affect candidate ranking and
acceptance, and what is the mechanism behind the gains?)

JUST PRESS F5 IN IDLE.  Put this file in the project folder (next to
ablation.py, pg_trainer.py, config.py, ...).  It does NOT modify ablation.py.

What it does
------------
It re-uses the proposal mechanism of V1 in ablation.py (column/operator
policy, epsilon-heuristic, linear annealing, same reward for that policy) and
changes ONLY the acceptance decision, so that the weights (alpha, beta, gamma)
are really used:

    dF = alpha * dSP/|SP_seed|  +  beta * (U_old - U_new)  -  gamma * dGapRatio
    accept  iff  dF >= 0           (optionally AND  dSP >= 0 : "SP gate")

SP is normalised by the seed SP, so that the SP and entropy terms are of
comparable magnitude (this addresses the "different numerical scale" remark).
The weights come from pg_trainer.PGTrainer.sample_weights(state) (Gaussian
policy + sigmoid, bounded in (0,1)) and are trained with REINFORCE.

Variants (edit VARIANT_LIST below)
    V1_baseline       : ablation.run_variant_rl_new (SP-greedy acceptance, no
                        weights) -- same run seed, for reference
    W_learned         : learned weights, acceptance by dF
    W_equal           : fixed equal weights (0.5, 0.5, 0.5), acceptance by dF
                        (control: isolates the effect of LEARNING the weights)
    W_learned_spgate  : learned weights, dF >= 0 AND dSP >= 0
    W_random          : random weights (control)

Reward given to the weight policy (WEIGHT_REWARD_MODE)
    "external" (default): realised progress  1000*(dSP_rel + dU_gain)  if the
        candidate was accepted, else 0.  It does NOT depend on the sampled
        weights, so the policy cannot "win" by simply enlarging the weights.
    "eq30": 1000*dF, i.e. a reward that itself contains the weights (as in
        Eq. 30 of the manuscript).  Beware: this can reward larger weights.

Diagnostics written for every run (the answer to the reviewer):
    flip_vs_equal_rate   : fraction of valid candidates whose accept/reject
                           decision differs between the learned weights and
                           equal weights (same candidate, same state)
    flip_vs_spgreedy_rate: same, versus the SP-greedy rule of V1
    med_abs_rel_sp / med_abs_du : median magnitude of the two normalised terms
    weight means in the explore and exploit phases

Outputs (in OUTPUT_DIR)
    results.csv         one row per (dataset, variant, seed)   [resumable]
    episode_log.csv     per-episode diagnostics
    summary_weights.csv means over datasets, with paired Wilcoxon tests
"""
from __future__ import annotations

import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    import config as base_cfg                      # noqa: F401
    from fasta_io import read_fasta
    from mafft_seed import run_mafft
    from scoring import sum_of_pairs
    from uncertainty import alignment_uncertainty, infer_sequence_type
    import ablation as A
    from pg_trainer import PGTrainer
except ImportError as e:                           # pragma: no cover
    print(f"\n[FATAL] Import failed: {e}")
    print("Run this script from the project folder (the one that contains "
          "ablation.py, pg_trainer.py, config.py ...).")
    sys.exit(1)

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

# ===========================================================================
# USER-EDITABLE SETTINGS
# ===========================================================================
INPUT_DIR = "input"
OUTPUT_DIR = "output_weights_exp"

DATASETS = [
    "1aboA_ref1", "1fjlA_ref1", "1hfh_ref1", "1idy_ref1", "1pfc_ref1",
    "1tgxA_ref1", "RNAstrAlign_group_I_intron_database__IA1",
]
SEEDS = [42]                 # add more seeds for a stronger test (e.g. 42-46)
BUDGET = 10000               # mutations per run (same as the main experiments)
EPISODE_LEN = 50             # steps per episode (as in ablation.py)

VARIANT_LIST = ["V1_baseline", "W_learned", "W_equal", "W_learned_spgate"]
WEIGHT_REWARD_MODE = "external"      # "external" | "eq30"
QUICK_MODE = False                   # True: 2 datasets, budget 500 (smoke test)
# ===========================================================================

WVARIANTS = {
    "W_learned":        dict(weights="learned", sp_gate=False),
    "W_equal":          dict(weights="equal",   sp_gate=False),
    "W_learned_spgate": dict(weights="learned", sp_gate=True),
    "W_random":         dict(weights="random",  sp_gate=False),
}


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


# ---------------------------------------------------------------------------
# One run of a weights-in-the-loop variant
# ---------------------------------------------------------------------------
def run_weighted(spec, seed_aln, run_seed, cfg, budget, seq_type,
                 reward_mode="external", episode_len=EPISODE_LEN):
    seed_aln = [s.upper() for s in seed_aln]
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    rng = np.random.default_rng(run_seed)

    policy = A.ColumnOperatorPolicy(feature_dim=10, hidden=192, n_operators=3)
    lr = _clip(float(getattr(cfg, "RL_LR", 0.005)), 1e-4, 1e-2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    baseline = 0.0

    wmode = spec["weights"]
    sp_gate = bool(spec["sp_gate"])
    wpol = PGTrainer(cfg) if wmode == "learned" else None

    current = list(seed_aln)
    best = list(seed_aln)
    best_sp = sum_of_pairs(seed_aln)
    sp_ref = max(1.0, abs(float(best_sp)))
    try:
        best_u = alignment_uncertainty(seed_aln, sequence_type=seq_type)
    except Exception:
        best_u = 1.0
    n_seq, L = len(seed_aln), len(seed_aln[0])
    cells = max(1, n_seq * L)

    n_episodes = max(1, budget // episode_len)
    stall_threshold = max(300, budget // 25)
    stall = 0
    n_mut = 0
    eps_start, eps_end = 0.7, 0.05

    ep_rows = []
    tot = dict(valid=0, accept=0, flip_eq=0, flip_v1=0)
    all_rel, all_du = [], []

    for ep in range(n_episodes):
        progress = ep / max(1, n_episodes - 1)
        epsilon = eps_start * (1 - progress) + eps_end * progress
        temperature = max(0.3, 1.5 * (1 - progress))
        prior_alpha = 2.5 * (1 - progress)

        ep_lp, ep_r = [], []          # column/operator policy
        w_lp, w_r = [], []            # weight policy
        wa, wb, wc = [], [], []
        e_valid = e_acc = e_flip_eq = e_flip_v1 = 0

        for _ in range(episode_len):
            if n_mut >= budget:
                break
            feats, entropies = A.compute_column_features(current, True)
            feats_t = torch.tensor(feats, dtype=torch.float32)

            if rng.random() < epsilon:                    # entropy heuristic
                w = np.array(entropies, dtype=float) + 1e-8
                w = w / w.sum()
                col = int(rng.choice(len(entropies), p=w))
                op = int(rng.integers(0, 3))
                log_prob = None
            else:
                col, op, log_prob = policy.sample(
                    feats_t, temperature, entropy_prior=entropies,
                    prior_alpha=prior_alpha)

            col_ent = entropies[col]
            cand = A.apply_rl_mutation(current, col, op, rng)
            n_mut += 1

            bad = (cand == current)
            if not bad:
                try:
                    A._validate_candidate(current, cand)
                except ValueError:
                    bad = True
            if bad:
                if log_prob is not None:
                    ep_lp.append(log_prob)
                    ep_r.append(-0.5)
                stall += 1
                continue

            sp_old = sum_of_pairs(current)
            sp_new = sum_of_pairs(cand)
            dsp = sp_new - sp_old
            u_new = best_u
            try:
                u_old = alignment_uncertainty(current, sequence_type=seq_type)
                u_new = alignment_uncertainty(cand, sequence_type=seq_type)
                du = u_old - u_new
            except Exception:
                du = 0.0
            local_du = A._local_entropy_change(current, cand, col, window=3)
            g_old = sum(s.count("-") for s in current)
            g_new = sum(s.count("-") for s in cand)
            dg = (g_new - g_old) / cells

            # --- proposal-policy reward: identical to V1 (weight independent)
            reward = (2.0 * dsp * (1.0 + 3.5 * col_ent) + 4.0 * du
                      + 3.0 * local_du
                      + 2.0 * (1.0 if sp_new > best_sp else 0.0))
            reward = _clip(reward, -10.0, 10.0)
            if log_prob is not None:
                ep_lp.append(log_prob)
                ep_r.append(reward)

            # --- weights
            wlp = None
            if wmode == "learned":
                a, b, c, wlp = wpol.sample_weights(current)
            elif wmode == "equal":
                a = b = c = 0.5
            else:                                          # random
                a, b, c = (1.0 / (1.0 + np.exp(-rng.normal(size=3)))).tolist()

            rel_sp = dsp / sp_ref
            dF = a * rel_sp + b * du - c * dg
            gate_ok = (dsp >= 0) if sp_gate else True
            accept = (dF >= 0) and gate_ok
            dF_eq = 0.5 * (rel_sp + du - dg)
            accept_eq = (dF_eq >= 0) and gate_ok
            accept_v1 = (dsp >= 0)

            e_valid += 1
            e_acc += int(accept)
            e_flip_eq += int(accept != accept_eq)
            e_flip_v1 += int(accept != accept_v1)
            wa.append(a); wb.append(b); wc.append(c)
            all_rel.append(abs(rel_sp)); all_du.append(abs(du))

            if wlp is not None:
                rw = (1000.0 * (rel_sp + du) if accept else 0.0) \
                    if reward_mode == "external" else 1000.0 * dF
                w_lp.append(wlp)
                w_r.append(_clip(rw, -10.0, 10.0))

            if accept:
                current = cand
                if sp_new > best_sp + 1.0:
                    best, best_sp, best_u, stall = list(current), sp_new, u_new, 0
                elif sp_new > best_sp - 2.0 and u_new < best_u - 0.005:
                    best, best_sp, best_u, stall = list(current), sp_new, u_new, 0
                else:
                    stall += 1
            if stall >= stall_threshold:
                current, stall = list(best), 0

        # ---- policy updates
        if ep_lp:
            returns = np.zeros(len(ep_r))
            R = 0.0
            for k in range(len(ep_r) - 1, -1, -1):
                R = ep_r[k] + 0.95 * R
                returns[k] = R
            adv = torch.tensor(returns - baseline, dtype=torch.float32)
            loss = sum(-lp * a_ for lp, a_ in zip(ep_lp, adv))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            baseline = 0.9 * baseline + 0.1 * float(np.mean(returns))
        if wpol is not None and w_lp:
            try:
                wpol.update(w_lp, w_r, gamma=0.95)
            except Exception:
                traceback.print_exc()

        tot["valid"] += e_valid
        tot["accept"] += e_acc
        tot["flip_eq"] += e_flip_eq
        tot["flip_v1"] += e_flip_v1
        ep_rows.append(dict(
            episode=ep, phase="explore" if ep < n_episodes // 2 else "exploit",
            n_valid=e_valid, n_accept=e_acc, n_flip_vs_equal=e_flip_eq,
            n_flip_vs_spgreedy=e_flip_v1,
            alpha=float(np.mean(wa)) if wa else np.nan,
            beta=float(np.mean(wb)) if wb else np.nan,
            gamma=float(np.mean(wc)) if wc else np.nan))

    ep_df = pd.DataFrame(ep_rows)
    v = max(1, tot["valid"])
    info = dict(
        n_valid=tot["valid"], accept_rate=tot["accept"] / v,
        flip_vs_equal_rate=tot["flip_eq"] / v,
        flip_vs_spgreedy_rate=tot["flip_v1"] / v,
        med_abs_rel_sp=float(np.median(all_rel)) if all_rel else np.nan,
        med_abs_du=float(np.median(all_du)) if all_du else np.nan)
    for ph in ("explore", "exploit"):
        sub = ep_df[ep_df.phase == ph]
        for nm in ("alpha", "beta", "gamma"):
            info[f"{nm}_{ph}"] = float(sub[nm].mean()) if len(sub) else np.nan
    return best, info, ep_df


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def _find_fasta(input_dir, name):
    for ext in (".fasta", ".fa", ".fna", ".fas"):
        p = input_dir / (name + ext)
        if p.exists():
            return p
    return None


def summarize(res, out_dir):
    if res.empty:
        return
    per_ds = res.groupby(["variant", "dataset"])[["SP", "CS", "U"]].mean()
    agg = per_ds.groupby("variant").mean()
    diag_cols = [c for c in ("accept_rate", "flip_vs_equal_rate",
                             "flip_vs_spgreedy_rate", "med_abs_rel_sp",
                             "med_abs_du", "alpha_explore", "alpha_exploit",
                             "beta_explore", "beta_exploit", "gamma_explore",
                             "gamma_exploit", "runtime_s") if c in res.columns]
    diag = res.groupby("variant")[diag_cols].mean()
    out = agg.join(diag)
    pairs = []
    try:
        from scipy.stats import wilcoxon
        piv = per_ds["SP"].unstack("variant")
        for a, b in (("W_learned", "W_equal"), ("W_learned", "V1_baseline"),
                     ("W_learned_spgate", "V1_baseline"),
                     ("W_learned_spgate", "W_learned")):
            if a in piv and b in piv:
                d = (piv[a] - piv[b]).dropna()
                p = float(wilcoxon(d).pvalue) if len(d) >= 5 and (d != 0).any() else np.nan
                pairs.append(dict(comparison=f"{a} vs {b}", n_datasets=len(d),
                                  mean_diff_SP=float(d.mean()), wilcoxon_p=p))
    except Exception:
        pass
    out.round(5).to_csv(out_dir / "summary_weights.csv")
    if pairs:
        pd.DataFrame(pairs).round(5).to_csv(out_dir / "summary_tests.csv", index=False)
    print("\n" + "=" * 70 + "\nSUMMARY (means over datasets)\n" + "=" * 70)
    print(out.round(4).to_string())
    if pairs:
        print("\nPaired Wilcoxon (SP, over dataset means):")
        print(pd.DataFrame(pairs).round(4).to_string(index=False))


def main():
    os.chdir(BASE)
    out_dir = BASE / OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = DATASETS[:2] if QUICK_MODE else DATASETS
    budget = 500 if QUICK_MODE else BUDGET

    cfg = A.make_cfg()
    if not hasattr(cfg, "RL_LR"):
        cfg.RL_LR = 0.005

    res_path = out_dir / "results.csv"
    log_path = out_dir / "episode_log.csv"
    done = set()
    if res_path.exists():
        old = pd.read_csv(res_path)
        done = set(zip(old["dataset"], old["variant"], old["seed"]))
        print(f"Resuming: {len(done)} runs already done.")

    t_start = time.time()
    for ds in datasets:
        fp = _find_fasta(BASE / INPUT_DIR, ds)
        if fp is None:
            print(f"[{ds}] FASTA not found in {INPUT_DIR}/ - skipped.")
            continue
        seqs = read_fasta(str(fp))
        try:
            seq_type = infer_sequence_type(seqs)
        except Exception:
            seq_type = "auto"
        seed_aln = run_mafft(seqs, cfg.MAFFT_CMD)
        for seed in SEEDS:
            run_seed = seed + A._stable_hash(ds, 1000)
            for vname in VARIANT_LIST:
                if (ds, vname, seed) in done:
                    continue
                t0 = time.time()
                print(f"[{ds}] seed={seed} {vname} ...", flush=True)
                ep_df = None
                try:
                    if vname == "V1_baseline":
                        best, _ = A.run_variant_rl_new(
                            A.VARIANTS["V1_Full_UARL"], seed_aln, seqs,
                            run_seed, cfg, budget)
                        info = {}
                    else:
                        best, info, ep_df = run_weighted(
                            WVARIANTS[vname], seed_aln, run_seed, cfg, budget,
                            seq_type, WEIGHT_REWARD_MODE)
                except Exception:
                    traceback.print_exc()
                    continue
                m = A.compute_metrics(best, seq_type)
                row = dict(dataset=ds, variant=vname, seed=seed,
                           run_seed=run_seed, SP=m["SP"], CS=m["CS"],
                           U=m["U"], AL=m["AL"],
                           runtime_s=round(time.time() - t0, 1), **info)
                pd.DataFrame([row]).to_csv(
                    res_path, mode="a", header=not res_path.exists(),
                    index=False)
                if ep_df is not None:
                    ep_df.insert(0, "seed", seed)
                    ep_df.insert(0, "variant", vname)
                    ep_df.insert(0, "dataset", ds)
                    ep_df.to_csv(log_path, mode="a",
                                 header=not log_path.exists(), index=False)
                print(f"    SP={m['SP']}  CS={m['CS']:.4f}  U={m['U']:.4f}  "
                      f"({row['runtime_s']}s)", flush=True)
    summarize(pd.read_csv(res_path), out_dir)
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min")
    print(f"Results in: {out_dir}")


if __name__ == "__main__":
    main()
