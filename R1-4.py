# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, csv, hashlib, json, math, random, time, traceback, shutil, subprocess, tempfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from ablation import (VARIANTS, make_cfg, ColumnOperatorPolicy, compute_column_features,
                      apply_rl_mutation, _validate_candidate, _local_entropy_change, compute_metrics, run_variant)
from mafft_seed import run_mafft
from scoring import sum_of_pairs
from uncertainty import alignment_uncertainty, infer_sequence_type

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / 'input'
REFERENCE_DIR = INPUT_DIR / 'reference'
OUTPUT_DIR = ROOT / 'R1-4'
DEFAULT_DATASETS = 10
DEFAULT_SEEDS = 10
SEED_START = 42
REPORT_REFERENCE_ORACLE = True
DEFAULT_BUDGET = 10000
QUICK_MODE = False
BLIND_GUIDE_SELECTION = True
GUIDE_PAIR_LIMIT = 64
REFERENCE_PROTECTED_DIAGNOSTIC = False
STRATEGIES = ('E1_entropy', 'E1_ranked', 'E2_mismatch', 'E3_sp', 'E4_gap', 'E5_random')
RUN_ABLATION = False
RUN_TARGETING = True
ABLATION_ARMS = tuple(next(k for k in VARIANTS if k.startswith(f'V{i}_')) for i in range(1,10))
V0 = next(k for k in VARIANTS if k.startswith('V0_'))
V1 = ABLATION_ARMS[0]
EXTS = {'.fasta', '.fa', '.fas', '.fna', '.afa'}
REF_EXTS = EXTS | {'.aln', '.clustal'}

# ---- NEW ----
DEFAULT_CLUSTALW_CMD = r'C:\Program Files (x86)\ClustalW2\clustalw2.exe'
OUTPUT_VERSION = 'v5'  # bumped so v4 results are not overwritten


def stable_seed(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8],16) % (2**31-1)


# ---- NEW: ClustalW2 runner ----
def run_clustalw(seqs, clustalw_cmd=None, timeout=300):
    """Run ClustalW2 on ungapped sequences, return aligned sequences in input order."""
    if not seqs:
        raise ValueError('Empty sequence list')
    cmd_path = Path(clustalw_cmd or DEFAULT_CLUSTALW_CMD)
    if not cmd_path.is_file():
        raise FileNotFoundError(f'ClustalW binary not found: {cmd_path}')
    with tempfile.TemporaryDirectory() as td:
        infile = Path(td) / 'in.fasta'
        outfile = Path(td) / 'out.fasta'
        with open(infile, 'w', encoding='utf-8') as fh:
            for i, s in enumerate(seqs):
                fh.write(f'>s{i}\n{s}\n')
        cmd = [str(cmd_path),
               f'-INFILE={infile}',
               f'-OUTFILE={outfile}',
               '-OUTPUT=FASTA',
               '-QUIET']
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
        except subprocess.CalledProcessError as e:
            stderr = e.stderr.decode('utf-8', errors='replace') if e.stderr else ''
            raise RuntimeError(f'ClustalW failed (exit {e.returncode}): {stderr[:500]}') from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f'ClustalW timed out after {timeout}s') from e
        if not outfile.is_file():
            raise RuntimeError('ClustalW produced no output file')
        from Bio import SeqIO
        recs = list(SeqIO.parse(str(outfile), 'fasta'))
        by_id = {r.id: str(r.seq).upper().replace('.', '-') for r in recs}
        missing = [f's{i}' for i in range(len(seqs)) if f's{i}' not in by_id]
        if missing:
            raise RuntimeError(f'ClustalW output missing {len(missing)} sequences')
        return [by_id[f's{i}'] for i in range(len(seqs))]


def target_priority(aln, entropies, strategy):
    if strategy == 'E1_entropy':
        return entropies
    L = len(aln[0]); n = len(aln)
    if strategy == 'E5_random':
        return np.ones(L)
    if strategy == 'E1_ranked':
        scores = np.asarray(entropies, float)
    else:
        scores = []
        for col in zip(*aln):
            c = Counter(col); g = c.pop('-', 0); m = n-g
            matches = sum(v*(v-1)//2 for v in c.values())
            if strategy == 'E2_mismatch':
                pairs = m*(m-1)//2
                s = 1-matches/pairs if pairs else 0.0
            elif strategy == 'E3_sp':
                s = -(2*matches - g*m - g*(g-1)//2)
            elif strategy == 'E4_gap':
                s = 2*g*m/max(1,n*(n-1))
            else:
                raise ValueError(strategy)
            scores.append(s)
        scores = np.asarray(scores, float)
    if not np.all(np.isfinite(scores)):
        raise ValueError('Nonfinite targeting scores')
    if np.ptp(scores) == 0:
        return np.ones(L)
    return (rankdata(scores, method='average')-1)/max(1,L-1)


# ---- MODIFIED: added `reference` param and 4th return value (history) ----
def run_arm(variant, seed_alignment, seqs, run_seed, cfg, budget, strategy,
            verbose=False, reference=None):
    """RL targeting. Also records SPS/TC (vs reference) at every new-best step."""
    seed_alignment = [s.upper() for s in seed_alignment]
    seqs = [s.upper() for s in seqs]

    if budget <= 0:
        return (list(seed_alignment),
                {"n_mutations": 0, "n_policy_updates": 0, "n_valid": 0, "n_accept": 0},
                [list(seed_alignment)],
                [])

    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    rng = np.random.default_rng(run_seed)

    try:
        seq_type = infer_sequence_type(seqs)
    except Exception:
        seq_type = "auto"

    use_uncertainty = variant.use_uncertainty
    use_eo = variant.use_eo

    policy = ColumnOperatorPolicy(feature_dim=10, hidden=192, n_operators=3)
    lr = float(getattr(cfg, "RL_LR", 0.005))
    lr = max(1e-4, min(1e-2, lr))
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    baseline = 0.0

    current = list(seed_alignment)
    best = list(seed_alignment)
    best_sp = sum_of_pairs(seed_alignment)
    try:
        best_u = alignment_uncertainty(seed_alignment, sequence_type=seq_type)
    except Exception:
        best_u = 1.0

    archive = [list(seed_alignment)]
    history = []

    # record seed entry in the trajectory
    if reference is not None:
        try:
            m0 = reference_scores(seed_alignment, reference)
            history.append(dict(episode=-1, step=-1, col=-1, op=-1,
                                sp=float(best_sp), u=float(best_u),
                                SPS=float(m0['SPS']), TC=float(m0['TC']),
                                event='seed'))
        except Exception:
            pass

    n_valid = n_accept = 0
    n_mutations = 0
    n_policy_updates = 0

    episode_len = 50
    n_episodes = max(1, math.ceil(budget / episode_len))

    stall_counter = 0
    stall_threshold = max(300, budget // 25)

    eps_start, eps_end = 0.7, 0.05

    for ep in range(n_episodes):
        progress = ep / max(1, n_episodes - 1)

        epsilon = eps_start * (1.0 - progress) + eps_end * progress
        temperature = max(0.3, 1.5 * (1.0 - progress))
        prior_alpha = (2.5 * (1.0 - progress)) if use_uncertainty else 0.0

        ep_log_probs = []
        ep_rewards = []

        for step in range(episode_len):
            if n_mutations >= budget:
                break

            feats, entropies = compute_column_features(current, use_uncertainty)
            feats_t = torch.tensor(feats, dtype=torch.float32)
            priority = target_priority(current, entropies, strategy)

            use_heuristic = (rng.random() < epsilon)

            if use_heuristic:
                if use_uncertainty:
                    w = np.array(priority, dtype=float) + 1e-8
                    w = w / w.sum()
                    col = int(rng.choice(len(entropies), p=w))
                else:
                    col = int(rng.integers(0, len(entropies)))
                op = int(rng.integers(0, 3))
                log_prob = None
            else:
                col, op, log_prob = policy.sample(
                    feats_t, temperature,
                    entropy_prior=(priority if use_uncertainty else None),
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

            n_valid += 1
            sp_old = sum_of_pairs(current)
            sp_new = sum_of_pairs(cand)
            delta_sp = sp_new - sp_old

            try:
                u_old = alignment_uncertainty(current, sequence_type=seq_type)
                u_new = alignment_uncertainty(cand, sequence_type=seq_type)
                delta_u = u_old - u_new
            except Exception as exc:
                raise RuntimeError("Entropy evaluation failed; cannot use a valid reward") from exc

            if use_uncertainty:
                local_delta_u = _local_entropy_change(current, cand, col, window=3)
            else:
                local_delta_u = 0.0

            is_new_best = 1.0 if sp_new > best_sp else 0.0

            if use_uncertainty:
                u_weight = 1.0 + 3.5 * col_entropy_before
                weighted_delta_sp = delta_sp * u_weight
            else:
                weighted_delta_sp = delta_sp

            reward = (
                2.0 * weighted_delta_sp
                + 4.0 * delta_u
                + 3.0 * local_delta_u
                + 2.0 * is_new_best
            )
            reward = max(-10.0, min(10.0, reward))

            if log_prob is not None:
                ep_log_probs.append(log_prob)
                ep_rewards.append(reward)

            if use_eo:
                accept = sp_new >= sp_old
            else:
                accept = True

            if accept:
                n_accept += 1
                current = cand

                best_updated = False
                if sp_new > best_sp + 1.0:
                    best = list(current); best_sp = sp_new; best_u = u_new
                    stall_counter = 0; best_updated = True
                elif (sp_new > best_sp - 2.0 and u_new < best_u - 0.005):
                    best = list(current); best_sp = sp_new; best_u = u_new
                    stall_counter = 0; best_updated = True
                else:
                    stall_counter += 1

                # ---- NEW: record SPS/TC at every improvement step ----
                if best_updated and reference is not None:
                    try:
                        m = reference_scores(best, reference)
                        history.append(dict(episode=ep, step=step, col=int(col), op=int(op),
                                            sp=float(best_sp), u=float(best_u),
                                            SPS=float(m['SPS']), TC=float(m['TC']),
                                            event='new_best'))
                    except Exception:
                        pass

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
            n_policy_updates += 1

        if (ep + 1) in {max(1, math.ceil(n_episodes * q / 4)) for q in (1, 2, 3, 4)}:
            archive.extend([list(best), list(current)])

        if verbose and (ep + 1) % max(1, n_episodes // 5) == 0:
            print(f"    ep {ep+1}/{n_episodes}  best_SP={best_sp:.1f}  "
                  f"best_U={best_u:.4f}  eps={epsilon:.2f}  "
                  f"prior={prior_alpha:.2f}")

    # record final entry
    if reference is not None:
        try:
            mf = reference_scores(best, reference)
            history.append(dict(episode=n_episodes, step=-1, col=-1, op=-1,
                                sp=float(best_sp), u=float(best_u),
                                SPS=float(mf['SPS']), TC=float(mf['TC']),
                                event='final'))
        except Exception:
            pass

    return best, {
        "n_mutations": n_mutations,
        "n_policy_updates": n_policy_updates,
        "n_valid": n_valid, "n_accept": n_accept,
    }, archive, history


def read_records(path):
    from Bio import SeqIO, AlignIO
    records = list(AlignIO.read(str(path), 'clustal')) if path.suffix.lower() in {'.aln','.clustal'} else list(SeqIO.parse(str(path),'fasta'))
    if len(records)<2: raise ValueError(f'Fewer than 2 sequences: {path}')
    ids = [r.id for r in records]
    seqs = [str(r.seq).upper().replace('.','-') for r in records]
    if any(not s.replace('-','') for s in seqs): raise ValueError(f'Empty sequence: {path}')
    return ids, seqs


def ungap(s): return s.replace('-','')


def validate(raw, aln):
    if len(raw)!=len(aln) or not aln or len(set(map(len,aln)))!=1 or any(ungap(a)!=ungap(b) for a,b in zip(raw,aln)):
        raise ValueError('Alignment failed residue identity/order or rectangularity check')


def reference_order(ids, raw, path):
    ri, rr = read_records(path)
    if len(ri)!=len(ids): raise ValueError('Reference sequence count mismatch')
    if len(set(ri))==len(ri) and len(set(ids))==len(ids) and set(ri)==set(ids):
        lookup=dict(zip(ri,rr)); ordered=[lookup[i] for i in ids]
    elif len(set(map(ungap,rr)))==len(rr) and set(map(ungap,rr))==set(raw):
        lookup={ungap(r):r for r in rr}; ordered=[lookup[s] for s in raw]
    elif [ungap(r) for r in rr]==raw and len(set(raw))==len(raw):
        ordered=rr
    else: raise ValueError('Cannot establish unambiguous reference mapping; check identifiers and sequences')
    validate(raw,ordered)
    return ordered


def positions(aln):
    return [[j for j,c in enumerate(s) if c!='-'] for s in aln]


def reference_scores(pred, ref):
    validate([ungap(x) for x in ref], pred)
    rc,pc=positions(ref),positions(pred)
    groups=defaultdict(list)
    for i,cols in enumerate(rc):
        for k,c in enumerate(cols): groups[c].append((i,k))
    counts=Counter(c for cols in pc for c in cols)
    total=correct=den_tc=hit_tc=den_all=hit_all=0
    for members in groups.values():
        n=len(members); q=Counter(pc[i][k] for i,k in members)
        exact=len(q)==1 and counts[next(iter(q))]==n
        den_all+=1; hit_all+=int(exact)
        if n<2: continue
        total+=n*(n-1)//2; correct+=sum(v*(v-1)//2 for v in q.values())
        den_tc+=1; hit_tc+=int(exact)
    return dict(SPS=correct/total if total else np.nan,
                TC=hit_tc/den_tc if den_tc else np.nan,
                TC_all_nonempty=hit_all/den_all if den_all else np.nan)


def guide_pairs(raw, dataset):
    from Bio.Align import PairwiseAligner
    aligner=PairwiseAligner(); aligner.mode='global'
    aligner.match_score=2; aligner.mismatch_score=-1
    aligner.open_gap_score=-3; aligner.extend_gap_score=-0.5
    n=len(raw); rng=random.Random(stable_seed('guides',dataset)); max_pairs=n*(n-1)//2
    if max_pairs<=GUIDE_PAIR_LIMIT: pairs=[(i,j) for i in range(n) for j in range(i+1,n)]
    else:
        chosen=set()
        while len(chosen)<GUIDE_PAIR_LIMIT: chosen.add(tuple(sorted(rng.sample(range(n),2))))
        pairs=sorted(chosen)
    guides=[]
    for i,j in pairs:
        a=aligner.align(raw[i],raw[j])[0]
        support=set()
        for (x,y),(u,v) in zip(a.aligned[0],a.aligned[1]):
            support.update(zip(range(int(x),int(y)),range(int(u),int(v))))
        guides.append((i,j,support))
    return guides


def guide_score(aln,guides):
    p=positions(aln); scores=[]
    for i,j,support in guides:
        inverse={c:k for k,c in enumerate(p[j])}
        predicted={(k,inverse[c]) for k,c in enumerate(p[i]) if c in inverse}
        den=len(predicted)+len(support)
        scores.append(2*len(predicted & support)/den if den else 1.0)
    return float(np.mean(scores))


def choose_blind(seed, archive, guides):
    best=list(seed); score=guide_score(seed,guides); initial=score
    for a in archive:
        s=guide_score(a,guides)
        if s>score+1e-12: best=list(a); score=s
    return best,initial,score


def write_fasta(path,ids,aln):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(f'>{i}\n{s}\n' for i,s in zip(ids,aln)),encoding='utf-8')


def atomic_csv(df,path):
    temp=path.with_suffix('.tmp'); df.to_csv(temp,index=False,encoding='utf-8-sig'); temp.replace(path)


def exact_signed_rank(d):
    d=np.round(np.asarray(d,float),12); d=d[np.isfinite(d)]; z=d[d!=0]
    if not len(z): return 1.0,np.nan,0
    ranks=np.rint(2*rankdata(abs(z))).astype(int); total=int(ranks.sum()); pos=int(ranks[z>0].sum())
    ways={0:1}
    for r in ranks:
        updated=ways.copy()
        for s,c in ways.items(): updated[s+int(r)]=updated.get(s+int(r),0)+c
        ways=updated
    p=sum(c for s,c in ways.items() if abs(2*s-total)>=abs(2*pos-total))/(2**len(z))
    return p,(2*pos-total)/total,len(z)


def holm(ps):
    ps=np.asarray(ps,float); out=np.full(len(ps),np.nan); finite=np.flatnonzero(np.isfinite(ps)); order=finite[np.argsort(ps[finite])]; mx=0
    for k,i in enumerate(order):
        mx=max(mx,min(1,(len(ps)-k)*ps[i])); out[i]=mx
    return out


def summarize(rows,out,seeds,datasets):
    if not rows:return
    df=pd.DataFrame(rows); metrics=['SP','CS','U','AL','SPS','TC','TC_all_nonempty','runtime_s','delta_SPS','delta_TC']
    for mode,sub in df[df['mode'].isin(['primary','blind_consistency','oracle_diagnostic'])].groupby('mode'):
        complete=[]; coverage=[]
        for ds in datasets:
            dsrows=sub[sub.dataset==ds]; expected={(a,s) for a in STRATEGIES for s in seeds}
            valid=dsrows[np.isfinite(dsrows.SPS)&np.isfinite(dsrows.TC)]
            observed=set(zip(valid.strategy,valid.seed))
            ok=expected==observed and len(valid)==len(expected)
            coverage.append(dict(dataset=ds,expected=len(expected),observed=len(observed),complete=ok))
            if ok:complete.append(ds)
        atomic_csv(pd.DataFrame(coverage),out/f'{mode}_coverage.csv')
        means=sub[sub.dataset.isin(complete)].groupby(['dataset','strategy'])[metrics].mean().reset_index()
        atomic_csv(means,out/f'{mode}_dataset_means.csv')
        if means.empty:continue
        summary=means.groupby('strategy')[metrics].agg(['mean','std','count']).reset_index(); summary.columns=['_'.join(filter(None,c)) if isinstance(c,tuple) else c for c in summary.columns]
        atomic_csv(summary,out/f'{mode}_strategy_summary.csv')
        outcomes=[]
        for arm,g in sub[sub.dataset.isin(complete)].groupby('strategy'):
            dd=means[means.strategy==arm]
            outcomes.append(dict(strategy=arm,n_runs=len(g),n_datasets=len(dd),runs_both_strictly_improved=int(((g.delta_SPS>0)&(g.delta_TC>0)).sum()),runs_neither_declined=int(((g.delta_SPS>=0)&(g.delta_TC>=0)).sum()),datasets_both_mean_improved=int(((dd.delta_SPS>0)&(dd.delta_TC>0)).sum()),datasets_neither_mean_declined=int(((dd.delta_SPS>=0)&(dd.delta_TC>=0)).sum())))
        atomic_csv(pd.DataFrame(outcomes),out/f'{mode}_improvement_counts.csv')
        if mode=='oracle_diagnostic':continue
        tests=[]
        for metric in ('SPS','TC'):
            pivot=means.pivot(index='dataset',columns='strategy',values=metric)
            for control in ('E1_entropy','E1_ranked'):
                for alternative in STRATEGIES:
                    if alternative==control or (control=='E1_ranked' and alternative=='E1_entropy'):continue
                    paired=pivot[[control,alternative]].dropna(); d=np.round((paired[control]-paired[alternative]).to_numpy(),12)
                    p,r,nz=exact_signed_rank(d) if len(d) else (np.nan,np.nan,0)
                    tests.append(dict(metric=metric,control=control,alternative=alternative,n_datasets=len(d),nonzero=nz,mean_difference=d.mean() if len(d) else np.nan,wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),p_raw=p,r_rb=r))
        tests=pd.DataFrame(tests); tests['p_holm']=holm(tests.p_raw); atomic_csv(tests,out/f'{mode}_paired_tests_holm.csv')


def summarize_ablation(rows, out, seeds, datasets):
    if not rows: return
    df = pd.DataFrame(rows)
    sub = df[df['mode'] == 'ablation_primary'].copy()
    base = df[df['mode'] == 'ablation_baseline'].copy()
    if sub.empty: return
    metrics = ['SP','CS','U','AL','SPS','TC','TC_all_nonempty','runtime_s','delta_SPS','delta_TC']
    expected = {(a, s) for a in ABLATION_ARMS for s in seeds}
    complete, coverage = [], []
    for ds in datasets:
        g = sub[sub.dataset == ds]; b = base[base.dataset == ds]
        valid = g[np.isfinite(g.SPS) & np.isfinite(g.TC)]
        observed = set(zip(valid.strategy, valid.seed))
        ok = (expected == observed and len(valid) == len(expected)
              and len(b) == 1 and np.isfinite(b.SPS.iloc[0]) and np.isfinite(b.TC.iloc[0]))
        coverage.append(dict(dataset=ds, expected=len(expected), observed=len(observed),
                             baseline_present=len(b)==1, complete=ok))
        if ok: complete.append(ds)
    atomic_csv(pd.DataFrame(coverage),out/'ablation_coverage.csv')
    means = sub[sub.dataset.isin(complete)].groupby(['dataset','strategy'])[metrics].mean().reset_index()
    means = pd.concat([means, base[base.dataset.isin(complete)][['dataset','strategy']+metrics]],ignore_index=True)
    atomic_csv(means,out/'ablation_dataset_means.csv')
    if means.empty: return
    summary = means.groupby('strategy')[metrics].agg(['mean','std','count']).reset_index()
    summary.columns = ['_'.join(filter(None,c)) if isinstance(c,tuple) else c for c in summary.columns]
    atomic_csv(summary,out/'ablation_strategy_summary.csv')
    outcomes=[]
    for arm,g in sub[sub.dataset.isin(complete)].groupby('strategy'):
        dd=means[means.strategy==arm]
        outcomes.append(dict(strategy=arm,n_runs=len(g),n_datasets=len(dd),
            runs_both_strictly_improved=int(((g.delta_SPS>0)&(g.delta_TC>0)).sum()),
            runs_neither_declined=int(((g.delta_SPS>=0)&(g.delta_TC>=0)).sum()),
            datasets_both_mean_improved=int(((dd.delta_SPS>0)&(dd.delta_TC>0)).sum()),
            datasets_neither_mean_declined=int(((dd.delta_SPS>=0)&(dd.delta_TC>=0)).sum())))
    atomic_csv(pd.DataFrame(outcomes),out/'ablation_improvement_counts.csv')
    tests=[]
    for metric in ('SPS','TC'):
        pivot=means.pivot(index='dataset',columns='strategy',values=metric)
        for alternative in (V0,)+ABLATION_ARMS[1:]:
            paired=pivot[[V1,alternative]].dropna()
            d=np.round((paired[V1]-paired[alternative]).to_numpy(),12)
            pv,r,nz=exact_signed_rank(d) if len(d) else (np.nan,np.nan,0)
            tests.append(dict(metric=metric,control=V1,alternative=alternative,n_datasets=len(d),nonzero=nz,
                mean_difference=d.mean() if len(d) else np.nan,wins=int((d>0).sum()),ties=int((d==0).sum()),
                losses=int((d<0).sum()),p_raw=pv,r_rb=r))
    tests=pd.DataFrame(tests); tests['p_holm']=holm(tests.p_raw)
    atomic_csv(tests,out/'ablation_paired_tests_holm.csv')
    internal=[]
    for metric in ('SP','CS','U'):
        pivot=means.pivot(index='dataset',columns='strategy',values=metric)
        for alternative in (V0,)+ABLATION_ARMS[1:]:
            paired=pivot[[V1,alternative]].dropna()
            d=np.round((paired[V1]-paired[alternative]).to_numpy(),12)
            if metric=='U': d=-d
            pv,r,nz=exact_signed_rank(d) if len(d) else (np.nan,np.nan,0)
            internal.append(dict(metric=metric,control=V1,alternative=alternative,n_datasets=len(d),nonzero=nz,
                mean_difference=d.mean() if len(d) else np.nan,wins=int((d>0).sum()),ties=int((d==0).sum()),
                losses=int((d<0).sum()),p_raw=pv,r_rb=r))
    internal=pd.DataFrame(internal); internal['p_holm']=holm(internal.p_raw)
    atomic_csv(internal,out/'ablation_internal_tests_holm.csv')


def audit_v1_e1(rows,out):
    if not rows: return
    df=pd.DataFrame(rows)
    a=df[(df['mode']=='ablation_primary') & (df['strategy']==V1)]
    b=df[(df['mode']=='primary') & (df['strategy']=='E1_entropy')]
    if a.empty or b.empty: return
    keys=['dataset','seed','run_seed']
    cols=keys+['SP','CS','U','AL','SPS','TC','alignment_sha256']
    joined=a[cols].merge(b[cols],on=keys,suffixes=('_V1','_E1'),validate='one_to_one')
    joined['identical_alignment']=joined.alignment_sha256_V1==joined.alignment_sha256_E1
    atomic_csv(joined,out/'V1_E1_equivalence_audit.csv')
    if not joined.identical_alignment.all():
        print('WARNING: V1 and E1 differ in at least one matched run; inspect equivalence audit before claiming identity.',flush=True)


def alignment_digest(aln):
    return hashlib.sha256('\n'.join(aln).encode()).hexdigest()


def select_best_seed(candidates, base, mode):
    if not candidates:
        raise ValueError('No completed candidate seeds')
    if mode == 'internal_SP':
        return max(candidates, key=lambda r: (float(r['SP']), -float(r['U']),
                                             float(r['CS']), -int(r['seed'])))
    if mode not in ('oracle_SPS','oracle_SPS_TC_floor'):
        raise ValueError(mode)
    eligible = [r for r in candidates if float(r['SPS']) >= float(base['SPS'])
                and (mode != 'oracle_SPS_TC_floor' or float(r['TC']) >= float(base['TC']))]
    return max([base]+eligible, key=lambda r:(float(r['SPS']), float(r['TC']),
                                             int(r['seed']) == -1, -int(r['seed'])))


def summarize_best_of_seeds(rows,out,seeds,datasets,run_ablation,run_targeting):
    if not rows or not (out/'mafft_baseline.csv').exists():
        return
    df=pd.DataFrame(rows)
    baselines=pd.read_csv(out/'mafft_baseline.csv',float_precision='round_trip').set_index('dataset')
    modes=['internal_SP']
    if REPORT_REFERENCE_ORACLE:
        modes+=['oracle_SPS','oracle_SPS_TC_floor']
    selections={m:[] for m in modes}
    audit=[]; coverage=[]
    families=[]
    if run_ablation: families.append(('ablation','ablation_primary',ABLATION_ARMS))
    if run_targeting: families.append(('targeting','primary',STRATEGIES))
    for family,source,arms in families:
        for ds in datasets:
            if ds not in baselines.index: continue
            b=baselines.loc[ds].to_dict()
            b.update(dataset=ds,seed=-1,run_seed=-1,mode='MAFFT',runtime_s=0.0,
                     delta_SPS=0.0,delta_TC=0.0)
            if not all(np.isfinite(float(b[k])) for k in ('SPS','TC','SP','U','CS')):
                raise ValueError(f'{ds}: invalid baseline for seed selection')
            for arm in arms:
                g=df[(df.dataset==ds)&(df.strategy==arm)&(df['mode']==source)]
                good=g.dropna(subset=['SPS','TC','SP','U','CS','runtime_s'])
                good=good[np.isfinite(good[['SPS','TC','SP','U','CS','runtime_s']]).all(axis=1)]
                complete=len(good)==len(g)==len(seeds) and set(good.seed)==set(seeds)
                coverage.append(dict(family=family,dataset=ds,strategy=arm,
                                     expected_seeds=len(seeds),valid_seeds=len(good),complete=complete))
                for r in good.to_dict('records'):
                    audit.append(dict(family=family,dataset=ds,strategy=arm,seed=int(r['seed']),
                        run_seed=int(r['run_seed']),SP=r['SP'],CS=r['CS'],U=r['U'],SPS=r['SPS'],TC=r['TC'],
                        MAFFT_SPS=b['SPS'],MAFFT_TC=b['TC'],delta_SPS=r['SPS']-b['SPS'],delta_TC=r['TC']-b['TC'],
                        SPS_improved=r['SPS']>b['SPS'],TC_improved=r['TC']>b['TC'],
                        both_improved=r['SPS']>b['SPS'] and r['TC']>b['TC'],
                        SPS_improved_TC_not_lower=r['SPS']>b['SPS'] and r['TC']>=b['TC']))
                if not complete: continue
                candidates=good.to_dict('records')
                total_runtime=float(good.runtime_s.sum())
                for mode in modes:
                    winner=select_best_seed(candidates,b,mode)
                    fallback=int(winner['seed'])==-1
                    source_file=(out/'seeds'/f'{ds}.fasta' if fallback else
                                 out/'alignments'/source/ds/arm/f"seed{int(winner['seed'])}.fasta")
                    if not source_file.is_file():
                        raise FileNotFoundError(f'Selected alignment missing: {source_file}')
                    _,aln=read_records(source_file)
                    if not fallback and winner.get('alignment_sha256')!=alignment_digest(aln):
                        raise ValueError(f'Alignment digest mismatch: {source_file}')
                    folder=out/('reference_oracle_diagnostic' if mode.startswith('oracle_') else 'best_of_seeds_internal')
                    dest=folder/'alignments'/mode/family/ds/f'{arm}.fasta'
                    dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(source_file,dest)
                    d1=float(winner['SPS']-b['SPS']); d2=float(winner['TC']-b['TC'])
                    if mode.startswith('oracle_'):
                        assert d1>=0
                        if mode=='oracle_SPS_TC_floor': assert d2>=0
                    selections[mode].append(dict(family=family,dataset=ds,strategy=arm,
                        selection_mode=mode,reference_used_for_selection=mode.startswith('oracle_'),
                        seeds_evaluated=len(candidates),selected_seed=int(winner['seed']),
                        selected_run_seed=int(winner['run_seed']),fallback_to_MAFFT=fallback,
                        SP=winner['SP'],CS=winner['CS'],U=winner['U'],AL=winner['AL'],
                        SPS=winner['SPS'],TC=winner['TC'],MAFFT_SPS=b['SPS'],MAFFT_TC=b['TC'],
                        delta_SPS=d1,delta_TC=d2,SPS_improved=d1>0,TC_improved=d2>0,
                        both_improved=d1>0 and d2>0,neither_declined=d1>=0 and d2>=0,
                        n_seeds_SPS_improved=int((good.SPS>b['SPS']).sum()),
                        n_seeds_both_improved=int(((good.SPS>b['SPS'])&(good.TC>b['TC'])).sum()),
                        n_seeds_SPS_improved_TC_not_lower=int(((good.SPS>b['SPS'])&(good.TC>=b['TC'])).sum()),
                        selected_run_runtime_s=winner['runtime_s'],total_refinement_runtime_s=total_runtime,
                        seed_generation_s=b['seed_generation_s'],alignment_file=str(dest.relative_to(out))))
    if coverage: atomic_csv(pd.DataFrame(coverage),out/'best_of_seeds_coverage.csv')
    if audit and REPORT_REFERENCE_ORACLE:
        ad=pd.DataFrame(audit).sort_values(['family','dataset','strategy','seed'])
        od=out/'reference_oracle_diagnostic'; od.mkdir(exist_ok=True)
        atomic_csv(ad,od/'all_seed_scores.csv')
        atomic_csv(ad[ad.SPS_improved],od/'seeds_improving_SPS.csv')
        atomic_csv(ad[ad.both_improved],od/'seeds_improving_both.csv')
    for mode,recs in selections.items():
        folder=out/('reference_oracle_diagnostic' if mode.startswith('oracle_') else 'best_of_seeds_internal')
        folder.mkdir(exist_ok=True)
        if not recs: continue
        d=pd.DataFrame(recs)
        atomic_csv(d,folder/f'{mode}_selected_seeds.csv')
        summaries=[]
        for family,source,arms in families:
            a=d[d.family==family]
            counts=a.groupby('dataset').strategy.nunique()
            complete=counts[counts==len(arms)].index
            a=a[a.dataset.isin(complete)]
            for arm,g in a.groupby('strategy'):
                summaries.append(dict(family=family,strategy=arm,selection_mode=mode,
                    reference_used_for_selection=mode.startswith('oracle_'),
                    n_datasets=len(g),expected_datasets=len(datasets),
                    all_datasets_complete=len(g)==len(datasets),
                    mean_SP=g.SP.mean(),mean_CS=g.CS.mean(),mean_U=g.U.mean(),
                    mean_SPS=g.SPS.mean(),mean_TC=g.TC.mean(),
                    mean_MAFFT_SPS=g.MAFFT_SPS.mean(),mean_MAFFT_TC=g.MAFFT_TC.mean(),
                    mean_delta_SPS=g.delta_SPS.mean(),mean_delta_TC=g.delta_TC.mean(),
                    SPS_wins=int((g.delta_SPS>0).sum()),SPS_ties=int((g.delta_SPS==0).sum()),
                    SPS_losses=int((g.delta_SPS<0).sum()),TC_wins=int((g.delta_TC>0).sum()),
                    TC_ties=int((g.delta_TC==0).sum()),TC_losses=int((g.delta_TC<0).sum()),
                    both_improved=int(g.both_improved.sum()),MAFFT_fallbacks=int(g.fallback_to_MAFFT.sum()),
                    mean_total_refinement_runtime_s=g.total_refinement_runtime_s.mean()))
        atomic_csv(pd.DataFrame(summaries),folder/f'{mode}_summary.csv')
    if not REPORT_REFERENCE_ORACLE: return
    notice=out/'reference_oracle_diagnostic'/'READ_ME.txt'
    notice.parent.mkdir(exist_ok=True)
    notice.write_text('REFERENCE-SELECTED ORACLE DIAGNOSTICS — NOT independent test performance.\n'
        'All prespecified seeds are executed and retained. Selection uses the same reference that scores SPS/TC.\n'
        'oracle_SPS maximizes SPS across the completed seeds and MAFFT; TC can decrease.\n'
        'oracle_SPS_TC_floor maximizes SPS with TC >= MAFFT, including MAFFT as fallback.\n'
        'A tie or fallback is NOT a strict improvement. No oracle significance tests are computed.\n'
        'Use primary/ablation_primary results and dataset-level Holm tests for independent comparisons.\n'
        'Do not present reference-selected scores as the independent accuracy of UARL-Align.\n',encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick',action='store_true')
    p.add_argument('--budget',type=int,default=DEFAULT_BUDGET)
    p.add_argument('--seeds',type=int,default=DEFAULT_SEEDS)
    p.add_argument('--datasets',default='')
    p.add_argument('--no-guides',action='store_true')
    p.add_argument('--oracle-diagnostic',action='store_true')
    p.add_argument('--ablation-only',action='store_true')
    p.add_argument('--targeting-only',action='store_true')
    # NEW: allow overriding ClustalW path from CLI
    p.add_argument('--clustalw',default=None,help='Path to clustalw2 binary')
    args=p.parse_args()
    quick=args.quick or QUICK_MODE
    budget=500 if quick else args.budget
    seeds=list(range(SEED_START,SEED_START+(2 if quick else args.seeds)))
    if budget<50 or budget%50 or not seeds:
        p.error('Positive seeds and budget divisible by 50 required (original episode length)')
    if args.ablation_only and args.targeting_only:
        p.error('Choose at most one experiment-family option')
    run_ablation=RUN_ABLATION and not args.targeting_only
    run_targeting=RUN_TARGETING and not args.ablation_only
    if not (run_ablation or run_targeting):
        p.error('Enable at least one experiment family')
    use_guides=run_targeting and BLIND_GUIDE_SELECTION and not args.no_guides
    oracle=run_targeting and (REFERENCE_PROTECTED_DIAGNOSTIC or args.oracle_diagnostic)
    family_suffix='_ablation_only' if not run_targeting else '_targeting_only' if not run_ablation else ''
    # NEW: bumped version -> fresh directory, v4 results preserved
    out=OUTPUT_DIR/(('quick_' if quick else 'controlled_')+OUTPUT_VERSION+family_suffix)
    out.mkdir(parents=True,exist_ok=True)
    files=sorted(f for f in INPUT_DIR.iterdir() if f.is_file() and f.suffix.lower() in EXTS)
    requested=set(filter(None,map(str.strip,args.datasets.split(','))))
    if requested: files=[f for f in files if f.stem in requested]
    if quick:files=files[:2]
    if not files or len({f.stem for f in files})!=len(files):
        raise ValueError('No inputs or duplicate dataset stems')
    if requested and not quick and requested!={f.stem for f in files}:
        raise ValueError('Requested dataset missing')
    if not quick and len(files)!=DEFAULT_DATASETS:
        raise ValueError(f'Expected exactly {DEFAULT_DATASETS} datasets, found {len(files)}. '
                         f'Put exactly ten FASTA files in input or use --datasets with ten comma-separated stems.')
    refs={}
    for f in files:
        candidates=[r for r in REFERENCE_DIR.iterdir() if r.is_file() and r.stem==f.stem and r.suffix.lower() in REF_EXTS]
        if len(candidates)!=1:
            raise ValueError(f'{f.stem}: expected exactly one matching reference, found {len(candidates)}')
        refs[f.stem]=candidates[0]
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    import ablation, config, scoring, uncertainty, mafft_seed, reward, fasta_io
    modules=[ablation,config,scoring,uncertainty,mafft_seed,reward,fasta_io]
    if run_ablation:
        import mutations
        modules.append(mutations)
    module_hashes={m.__name__:digest(Path(m.__file__)) for m in modules}
    # NEW: record clustalw cmd in manifest
    clustalw_cmd = args.clustalw or getattr(config, 'CLUSTALW_CMD', DEFAULT_CLUSTALW_CMD)
    manifest=dict(budget=budget,seeds=seeds,
                  strategies=STRATEGIES if run_targeting else [],
                  ablation_arms=ABLATION_ARMS if run_ablation else [],
                  ablation_best_of_n=False,
                  best_of_seed_reference_oracle=REPORT_REFERENCE_ORACLE,
                  guide=use_guides,oracle=oracle,
                  clustalw_cmd=str(clustalw_cmd),
                  seed_selection='best_of_MAFFT_and_ClustalW_by_(SPS,TC)',
                  trajectory_logging=True,
                  files={f.stem:[digest(f),digest(refs[f.stem])] for f in files},
                  script=digest(Path(__file__)),modules=module_hashes)
    manifest=json.loads(json.dumps(manifest)); mp=out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise RuntimeError('Experiment settings or files changed. Rename the current output directory before a new experiment.')
    mp.write_text(json.dumps(manifest,indent=2))
    csv_path=out/'per_run_results.csv'
    rows=pd.read_csv(csv_path,float_precision='round_trip').to_dict('records') if csv_path.exists() else []
    done={(r['dataset'],r['strategy'],int(r['seed'])) for r in rows if r['mode'] in ('primary','ablation_primary','ablation_baseline')}
    print(f'Datasets: {len(files)} | Seeds: {seeds} | '
          f'Refinement runs: {len(files)*len(seeds)*((len(STRATEGIES) if run_targeting else 0)+(len(ABLATION_ARMS) if run_ablation else 0))}',
          flush=True)
    cfg=make_cfg()
    error_path=out/'errors.csv'
    errors=pd.read_csv(error_path).to_dict('records') if error_path.exists() else []
    try:
        for f in files:
            ds=f.stem
            ids,raw=read_records(f); raw=list(map(ungap,raw))
            ref=reference_order(ids,raw,refs[ds])
            seq_type=infer_sequence_type(raw)

            # ============= NEW SEED SELECTION: MAFFT vs ClustalW =============
            seed_candidates = []   # list of (source_name, alignment)
            seed_log = []

            mafft_path = out/'seeds'/'mafft'/f'{ds}.fasta'
            if mafft_path.exists():
                _, seed_mafft = read_records(mafft_path)
                validate(raw, seed_mafft)
                seed_candidates.append(('mafft', seed_mafft))
            else:
                try:
                    t_mafft = time.perf_counter()
                    seed_mafft = [str(s).upper().replace('.','-') for s in run_mafft(raw, cfg.MAFFT_CMD)]
                    validate(raw, seed_mafft)
                    write_fasta(mafft_path, ids, seed_mafft)
                    seed_candidates.append(('mafft', seed_mafft))
                    print(f'  [seed] MAFFT ok in {time.perf_counter()-t_mafft:.2f}s', flush=True)
                except Exception as e:
                    print(f'  [seed] MAFFT failed: {e}', flush=True)
                    errors.append(dict(dataset=ds, strategy='mafft_seed', seed=-1, error=str(e)))
                    atomic_csv(pd.DataFrame(errors), out/'errors.csv')

            clustalw_path = out/'seeds'/'clustalw'/f'{ds}.fasta'
            if clustalw_path.exists():
                _, seed_cw = read_records(clustalw_path)
                validate(raw, seed_cw)
                seed_candidates.append(('clustalw', seed_cw))
            else:
                try:
                    t_cw = time.perf_counter()
                    seed_cw = run_clustalw(raw, clustalw_cmd)
                    validate(raw, seed_cw)
                    write_fasta(clustalw_path, ids, seed_cw)
                    seed_candidates.append(('clustalw', seed_cw))
                    print(f'  [seed] ClustalW ok in {time.perf_counter()-t_cw:.2f}s', flush=True)
                except Exception as e:
                    print(f'  [seed] ClustalW failed: {e}', flush=True)
                    errors.append(dict(dataset=ds, strategy='clustalw_seed', seed=-1, error=str(e)))
                    atomic_csv(pd.DataFrame(errors), out/'errors.csv')

            if not seed_candidates:
                raise RuntimeError(f'{ds}: no valid seed alignment produced by MAFFT or ClustalW')

            # Pick the candidate with better (SPS, TC). Ties prefer the one already
            # listed first (MAFFT), so MAFFT wins ties by construction.
            best_key = None
            seed = None
            best_seed_name = None
            for name, s in seed_candidates:
                m = reference_scores(s, ref)
                seed_log.append(dict(dataset=ds, seed_source=name,
                                     SPS=float(m['SPS']), TC=float(m['TC'])))
                print(f'  [seed] candidate {name}: SPS={m["SPS"]:.6f} TC={m["TC"]:.6f}', flush=True)
                key = (m['SPS'], m['TC'])
                if best_key is None or key > best_key:
                    best_key = key; best_seed_name = name; seed = s
            print(f'  [seed] SELECTED: {best_seed_name}', flush=True)
            write_fasta(out/'seeds'/f'{ds}.fasta', ids, seed)  # canonical selected seed

            seed_log_path = out/'seed_candidates.csv'
            if seed_log_path.exists():
                existing = pd.read_csv(seed_log_path).to_dict('records')
                existing = [r for r in existing if r.get('dataset') != ds]
                existing.extend(seed_log)
                atomic_csv(pd.DataFrame(existing), seed_log_path)
            else:
                atomic_csv(pd.DataFrame(seed_log), seed_log_path)

            validate(raw, seed)
            base=reference_scores(seed,ref)
            # ===================================================================

            if not np.isfinite(base['SPS']) or not np.isfinite(base['TC']):
                raise ValueError(f'{ds}: no informative reference residue pairs/columns')

            t0=time.perf_counter()
            baseline_path=out/'mafft_baseline.csv'
            previous=pd.read_csv(baseline_path,float_precision='round_trip').to_dict('records') if baseline_path.exists() else []
            if not any(r['dataset']==ds for r in previous):
                # NEW: record seed_source (mafft / clustalw) in the baseline
                previous.append(dict(dataset=ds, seed_source=best_seed_name,
                                     **compute_metrics(seed,seq_type),**base,
                                     seed_generation_s=time.perf_counter()-t0))
                atomic_csv(pd.DataFrame(previous),baseline_path)
            base_record=next(r for r in previous if r['dataset']==ds)

            if run_ablation and (ds,V0,-1) not in done:
                rows.append(dict(dataset=ds,strategy=V0,seed=-1,run_seed=-1,mode='ablation_baseline',
                    seed_source=best_seed_name,
                    **compute_metrics(seed,seq_type),**base,seed_SPS=base['SPS'],seed_TC=base['TC'],
                    delta_SPS=0.,delta_TC=0.,both_strictly_improved=False,neither_declined=True,
                    runtime_s=0.,seed_generation_s=base_record['seed_generation_s'],nominal_budget=0,
                    n_mutations=0,n_policy_updates=0,alignment_sha256=alignment_digest(seed)))
                atomic_csv(pd.DataFrame(rows),csv_path); done.add((ds,V0,-1))

            print(f'\n{ds} | SEED[{best_seed_name}] SPS={base["SPS"]:.6f}, TC={base["TC"]:.6f}',flush=True)

            guide_start=time.perf_counter()
            guides=guide_pairs(raw,ds) if use_guides else None
            guide_setup=time.perf_counter()-guide_start if use_guides else 0.0

            for s in seeds:
                for arm in ((STRATEGIES if run_targeting else ()) + (ABLATION_ARMS if run_ablation else ())):
                    if (ds,arm,s) in done: continue
                    print(f'{arm} seed={s} ...',flush=True)
                    try:
                        start=time.perf_counter()
                        is_ablation=arm in ABLATION_ARMS
                        run_cfg=make_cfg(RANDOM_SEED=s,USE_BEST_OF_N=False,BEST_OF_N=1)
                        history = []
                        if is_ablation:
                            result,info=run_variant(VARIANTS[arm],list(seed),list(raw),stable_seed(ds,s),run_cfg,budget)
                            archive=[]
                        else:
                            # NEW: pass reference so SPS/TC can be recorded per improvement
                            result,info,archive,history=run_arm(
                                VARIANTS[V1], seed, raw, stable_seed(ds,s),
                                run_cfg, budget, arm, True, reference=ref)
                        elapsed=time.perf_counter()-start
                        validate(raw,result)
                        outputs=[('ablation_primary' if is_ablation else 'primary',result,elapsed,{})]
                        if guides is not None and not is_ablation:
                            g0=time.perf_counter()
                            selected,g_seed,g_final=choose_blind(seed,archive+[result],guides)
                            selection_time=time.perf_counter()-g0
                            outputs.append(('blind_consistency',selected,elapsed+guide_setup+selection_time,
                                            dict(guide_seed=g_seed,guide_final=g_final)))
                        if oracle and not is_ablation:
                            ss=reference_scores(result,ref)
                            keep=ss['SPS']>=base['SPS'] and ss['TC']>=base['TC']
                            outputs.append(('oracle_diagnostic',result if keep else seed,elapsed,
                                            dict(fallback_to_mafft=not keep)))
                        new_rows=[]
                        for mode,aln,rt,extra in outputs:
                            validate(raw,aln)
                            m=compute_metrics(aln,seq_type)
                            sc=reference_scores(aln,ref)
                            d1=sc['SPS']-base['SPS']; d2=sc['TC']-base['TC']
                            write_fasta(out/'alignments'/mode/ds/arm/f'seed{s}.fasta',ids,aln)
                            new_rows.append(dict(dataset=ds,strategy=arm,seed=s,
                                run_seed=stable_seed(ds,s),mode=mode,**m,**sc,
                                seed_SPS=base['SPS'],seed_TC=base['TC'],
                                delta_SPS=d1,delta_TC=d2,
                                both_strictly_improved=d1>0 and d2>0,
                                neither_declined=d1>=0 and d2>=0,
                                runtime_s=rt,nominal_budget=budget,
                                seed_generation_s=base_record['seed_generation_s'],
                                alignment_sha256=alignment_digest(aln),**info,**extra))
                            print(f'  {mode}: SPS={sc["SPS"]:.6f} ({d1:+.6f}) TC={sc["TC"]:.6f} ({d2:+.6f})',flush=True)
                        rows.extend(new_rows)
                        atomic_csv(pd.DataFrame(rows),csv_path)
                        done.add((ds,arm,s))

                        # ========== NEW: save SPS/TC trajectory per run ==========
                        if history:
                            traj_dir = out/'trajectories'/ds/arm
                            traj_dir.mkdir(parents=True, exist_ok=True)
                            atomic_csv(pd.DataFrame(history), traj_dir/f'seed{s}.csv')
                        # =========================================================
                    except Exception as e:
                        errors.append(dict(dataset=ds,strategy=arm,seed=s,error=str(e)))
                        atomic_csv(pd.DataFrame(errors),out/'errors.csv')
                        traceback.print_exc()
    except KeyboardInterrupt:
        print('Interrupted: completed runs saved; rerun identical settings to resume.',flush=True)
    finally:
        summarize(rows,out,seeds,[f.stem for f in files])
        summarize_ablation(rows,out,seeds,[f.stem for f in files])
        audit_v1_e1(rows,out)
        summarize_best_of_seeds(rows,out,seeds,[f.stem for f in files],run_ablation,run_targeting)
    print('Output:',out,flush=True)


if __name__=='__main__':
    main()
