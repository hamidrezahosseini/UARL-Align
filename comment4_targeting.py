"""Controlled column-targeting experiment for UARL-Align, Reviewer 1 Comment 4.

Python 3.9+. Run with IDLE/F5 or command line. The *original* refinement engine
must be provided via uarl_adapter.py; this file never implements a substitute
RL/EO algorithm. Run --self-test to test this harness without that engine.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import logging
import math
import random
import statistics
import sys
import time
import traceback

import numpy as np
from scipy.stats import rankdata

# ======================= USER SETTINGS (IDLE/F5) ==========================
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'datasets.csv'
ADAPTER = HERE / 'uarl_adapter.py'
OUTPUT = HERE / 'results_comment4'
SEEDS = (42, 43, 44, 45, 46)
EPISODES = 200
STEPS_PER_EPISODE = 50
SWITCH_EPISODE = 100
# Update ENGINE_VERSION whenever your original implementation/config changes.
ENGINE_VERSION = 'REPLACE_WITH_EXACT_ROUND2_CODE_VERSION'
# Do not choose these based on the observed results.
STRATEGIES = ('T0', 'T1', 'T2', 'T3', 'T4', 'T5')
# ========================================================================
NAMES = {'T0': 'Original entropy', 'T1': 'Ranked entropy',
         'T2': 'Ranked mismatch', 'T3': 'Ranked low local SP',
         'T4': 'Ranked gap fraction', 'T5': 'Uniform random'}
METRICS = ('SP', 'CS', 'U', 'SPS', 'TC')
SETTINGS = dict(episodes=EPISODES, steps_per_episode=STEPS_PER_EPISODE,
                switch_episode=SWITCH_EPISODE,
                nominal_steps=EPISODES * STEPS_PER_EPISODE)


def alignment_array(rows, alphabet='ACGT'):
    """Rectangular nucleotide alignment, no change to row or column positions."""
    rows = list(rows)
    if len(rows) < 2 or not rows[0] or len({len(r) for r in rows}) != 1:
        raise ValueError('Expected >=2 nonempty equal-length alignment rows')
    a = np.array([list(r.upper()) for r in rows], dtype='U1')
    # RNA is evaluated as A,C,G,U; no silent T/U conversion in reference checks.
    if alphabet not in ('ACGT', 'ACGU'):
        raise ValueError('alphabet must be ACGT or ACGU')
    other = 'U' if alphabet == 'ACGT' else 'T'
    if np.any(a == other):
        raise ValueError(f'Found {other} with alphabet {alphabet}; verify dataset alphabet')
    return a


def column_scores(rows, alphabet='ACGT', match=2.0, mismatch=0.0, gap=-1.0):
    """Target scores, not replacements for the original reward/state/fitness.

    T1-T5 share columns with >=2 canonical nucleotides. Ambiguous symbols
    are excluded from entropy/mismatch and local SP. Gap score uses N rows
    (a non-gap ambiguous character counts as non-gap). Gap-gap scores zero.
    Match/mismatch/gap defaults follow manuscript Eq. 4; verify actual code.
    """
    a = alignment_array(rows, alphabet)
    n = a.shape[0]
    counts = np.stack([(a == c).sum(axis=0) for c in alphabet]).astype(float)
    m = counts.sum(axis=0)
    g = (a == '-').sum(axis=0).astype(float)
    eligible = np.flatnonzero(m >= 2)
    p = np.divide(counts, m, out=np.zeros_like(counts), where=m > 0)
    logp = np.zeros_like(p)
    np.log(p, out=logp, where=p > 0)
    entropy = -(p * logp).sum(axis=0)
    identical = (counts * (counts - 1) / 2).sum(axis=0)
    residue_pairs = m * (m - 1) / 2
    differing = residue_pairs - identical
    mismatch_fraction = np.divide(differing, residue_pairs,
                                  out=np.zeros_like(m), where=residue_pairs > 0)
    local_sp = match * identical + mismatch * differing + gap * g * m
    gap_fraction = 2 * g * (n - g) / (n * (n - 1))
    return eligible, {'T1': entropy, 'T2': mismatch_fraction,
                      'T3': -local_sp, 'T4': gap_fraction,
                      'T5': np.ones(a.shape[1])}


def ranked_distribution(rows, strategy, alphabet='ACGT', scoring=(2., 0., -1.)):
    """Common eligible pool and mean-rank weighting for T1-T4; uniform T5.
    Ties are averaged, and equal scores give exactly uniform probabilities.
    Empty pool => no proposal (no unreported fallback to other columns).
    """
    if strategy == 'T0':
        raise ValueError('T0 must use the original, unchanged native selector')
    eligible, scores = column_scores(rows, alphabet, *scoring)
    if not len(eligible):
        return eligible, np.array([], dtype=float)
    if strategy == 'T5':
        weights = np.ones(len(eligible))
    else:
        weights = rankdata(scores[strategy][eligible], method='average')
    return eligible, weights / weights.sum()


class TargetSelector:
    """Hook called once for each column choice, on the *current candidate parent*.
    Keep the engine's mutation/acceptance code identical. Use a dedicated RNG
    for targeting in all arms if supported; preserve native T0 selector.
    """
    def __init__(self, strategy, alphabet, seed, scoring=(2., 0., -1.)):
        self.strategy = strategy
        self.alphabet = alphabet
        self.scoring = scoring
        self.rng = np.random.default_rng(seed)
        self.calls = 0
        self.empty = 0
        self.column_count_sum = 0

    def distribution(self, rows):
        indices, probs = ranked_distribution(rows, self.strategy, self.alphabet, self.scoring)
        self.calls += 1
        self.column_count_sum += len(indices)
        self.empty += int(not len(indices))
        return indices, probs

    def __call__(self, rows):
        indices, probs = self.distribution(rows)
        if not len(indices):
            return None
        return int(self.rng.choice(indices, p=probs))


def read_fasta(path):
    """Strict first-token FASTA IDs, uppercase, '-' as gap, no automatic remapping."""
    result = {}
    key = None
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            parts = line[1:].split()
            if not parts or parts[0] in result:
                raise ValueError(f'Invalid/duplicate FASTA ID in {path}: {line}')
            key = parts[0]
            result[key] = ''
        elif key is None:
            raise ValueError(f'Sequence before FASTA header in {path}')
        else:
            result[key] += ''.join(line.split()).upper()
    if not result or any(not v for v in result.values()):
        raise ValueError(f'Empty FASTA or sequence: {path}')
    if any(not set(s) <= set('ACGTURYSWKMBDHVN-') for s in result.values()):
        raise ValueError(f'Unsupported character in {path}; normalize explicitly before running')
    return result


def write_fasta(path, ids, rows):
    with Path(path).open('w', encoding='utf-8') as f:
        for name, seq in zip(ids, rows):
            f.write(f'>{name}\n')
            for i in range(0, len(seq), 80):
                f.write(seq[i:i+80] + '\n')


def ungap(s):
    return s.replace('-', '')


def check_rows(rows, seed_rows, alphabet, require_nonincreasing=True):
    rows = [r.upper() for r in rows]
    alignment_array(rows, alphabet)
    if len(rows) != len(seed_rows) or any(ungap(r) != ungap(s) for r, s in zip(rows, seed_rows)):
        raise ValueError('Alignment violates input residue identity/order or row order')
    if require_nonincreasing and len(rows[0]) > len(seed_rows[0]):
        raise ValueError('Output width exceeds seed width: inconsistent with current row-wise operator')
    if any(all(r[j] == '-' for r in rows) for j in range(len(rows[0]))):
        raise ValueError('All-gap column retained: inconsistent with current manuscript')
    return rows


def ordered_reference(ref, ids, seed_rows, alphabet):
    if set(ref) != set(ids):
        raise ValueError('Reference/seed FASTA IDs differ; explicitly reconcile IDs before running')
    rows = [ref[i] for i in ids]
    alignment_array(rows, alphabet)
    if any(ungap(r) != ungap(s) for r, s in zip(rows, seed_rows)):
        raise ValueError('Reference/seed ungapped sequences differ (no automatic translation or conversion)')
    return rows


def col_signatures(rows):
    """Column signatures are per-sequence residue positions (1-based), not letters."""
    pos = [0] * len(rows)
    for chars in zip(*rows):
        col = []
        for i, c in enumerate(chars):
            if c != '-':
                pos[i] += 1
                col.append(pos[i])
            else:
                col.append(0)
        yield tuple(col)


def reference_scores(pred, ref, core_columns=None):
    """SPS recall of reference-aligned residue pairs and TC recall of columns.
    Full reference by default; optional mask is explicit zero-based column set.
    Includes non-gap ambiguous symbols as residue positions. All-gap ref columns
    excluded. Does not use reference in refinement. Check against prior scorer.
    """
    pcols = list(col_signatures(pred))
    rcols = [c for j, c in enumerate(col_signatures(ref))
             if any(c) and (core_columns is None or j in core_columns)]
    pset = set(pcols)
    # Map each residue to predicted column index; no giant pair-set allocation.
    ppos = [{p: j for j, c in enumerate(pcols) if (p := c[i])}
            for i in range(len(pred))]
    num = den = 0
    for col in rcols:
        present = [ppos[i][p] for i, p in enumerate(col) if p]
        den += len(present) * (len(present) - 1) // 2
        for k in set(present):
            count = present.count(k)
            num += count * (count - 1) // 2
    tc_num = sum(c in pset for c in rcols)
    return dict(SPS=num / den if den else None,
                TC=tc_num / len(rcols) if rcols else None,
                SPS_numerator=num, SPS_denominator=den,
                TC_numerator=tc_num, TC_denominator=len(rcols))


def read_core(path, width):
    if not path:
        return None
    # Text file: one 1-based reference column index per line (or whitespace).
    values = [int(x) - 1 for x in Path(path).read_text().split()]
    if not values or len(set(values)) != len(values) or min(values) < 0 or max(values) >= width:
        raise ValueError(f'Invalid 1-based core column list: {path}')
    return set(values)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(path):
    base = Path(path).resolve().parent
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        entries = list(csv.DictReader(f))
    seen = set()
    for item in entries:
        d = item['dataset'].strip()
        if not d or d in seen or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in d):
            raise ValueError(f'Invalid/duplicate dataset name: {d}')
        seen.add(d)
        item['dataset'] = d
        item['alphabet'] = item['alphabet'].strip().upper()
        for key in ('seed_fasta', 'reference_fasta', 'core_columns'):
            val = item.get(key, '').strip()
            item[key] = (base / val).resolve() if val else None
        if not item['seed_fasta']:
            raise ValueError(f'Missing seed_fasta for {d}')
        if item['core_columns'] and not item['reference_fasta']:
            raise ValueError(f'Core mask without reference for {d}')
    if not entries:
        raise ValueError('Empty manifest')
    return entries


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # CPU/thread settings and deterministic mode belong to the original engine.


def stable_seed(dataset, seed, label):
    return int.from_bytes(hashlib.sha256(f'{dataset}:{seed}:{label}'.encode()).digest()[:4], 'big')


def load_adapter(path):
    if not Path(path).exists():
        raise FileNotFoundError(f'Original engine adapter missing: {path}')
    sys.path.insert(0, str(Path(path).resolve().parent))
    spec = importlib.util.spec_from_file_location('uarl_experiment_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, 'READY', False) is not True:
        raise RuntimeError('Adapter is not integrated. Wire the original engine and set READY=True only after validation.')
    if not callable(getattr(module, 'refine', None)):
        raise TypeError('Adapter must expose refine(seed_rows, *, seed, selector, settings, alphabet)')
    return module


def json_write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows, columns=None):
    rows = list(rows)
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def exact_signed_rank(diffs, tol=1e-12):
    """Two-sided exact sign-permutation Wilcoxon; drop zero differences.
    For n>20 use deterministic Monte Carlo sign permutations (not 'exact').
    Average ranks handle ties. Dataset-level paired differences, not seeds.
    """
    d = np.asarray(diffs, dtype=float)
    d = np.round(d, 12)
    d = d[np.abs(d) > tol]
    n = len(d)
    if not n:
        return 1., 0., 0, 'all_zero'
    ranks = rankdata(np.abs(d), method='average')
    observed = float(np.dot(np.sign(d), ranks))
    rb = observed / ranks.sum()
    if n <= 20:
        # Repeated expansion is exact for integer/half-integer ranks.
        values = np.array([0.])
        for rank in ranks:
            values = np.concatenate((values + rank, values - rank))
        p = float(np.mean(np.abs(values) >= abs(observed) - tol))
        method = 'exact_sign_permutation'
    else:
        rng = np.random.default_rng(20261212)
        exceed = 0
        reps = 100000
        for _ in range(reps // 1000):
            signs = rng.choice([-1, 1], size=(1000, n))
            exceed += int((np.abs(signs @ ranks) >= abs(observed) - tol).sum())
        p = (exceed + 1) / (reps + 1)
        method = 'monte_carlo_sign_permutation_100000'
    return p, float(rb), n, method


def holm(ps):
    order = np.argsort(ps)
    out = np.empty(len(ps))
    running = 0.
    for i, j in enumerate(order):
        running = max(running, (len(ps)-i) * ps[j])
        out[j] = min(1., running)
    return out.tolist()


def summarize(rows, out, expected_seeds, strategies=STRATEGIES):
    """Complete blocks only: a dataset is included iff every arm has every seed.
    Dataset means receive equal weights. No pseudoreplication of seeds.
    """
    groups = {}
    for r in rows:
        if r['status'] != 'ok':
            continue
        key = (r['dataset'], r['strategy'])
        if r['seed'] in groups.setdefault(key, {}):
            raise ValueError(f'Duplicate result: {key}, seed {r["seed"]}')
        groups[key][r['seed']] = r
    datasets = sorted({r['dataset'] for r in rows})
    complete = [d for d in datasets if all(set(groups.get((d, s), {})) == set(expected_seeds) for s in strategies)]
    audit = [{'dataset': d, 'complete_all_arms': d in complete,
              'missing_blocks': ';'.join(f'{s}:{k}' for s in strategies for k in expected_seeds
                                          if k not in groups.get((d,s), {}))} for d in datasets]
    write_csv(out / 'coverage.csv', audit)
    fields = (*METRICS, 'runtime_s', 'steps', 'candidate_evaluations', 'target_calls', 'empty_target_calls')
    means = []
    for d in complete:
        for s in strategies:
            r = {'dataset': d, 'strategy': s, 'name': NAMES[s], 'n_seeds': len(expected_seeds)}
            for m in fields:
                vals = [groups[d,s][k].get(m) for k in expected_seeds]
                valid = [v for v in vals if v is not None and math.isfinite(float(v))]
                r[m] = statistics.mean(valid) if len(valid) == len(vals) else None
                r[m+'_sd_seeds'] = statistics.stdev(valid) if len(valid) == len(vals) and len(valid)>1 else None
            means.append(r)
    write_csv(out / 'dataset_means.csv', means, ['dataset','strategy','name','n_seeds'] + [x for m in fields for x in (m,m+'_sd_seeds')])
    lookup = {(r['dataset'], r['strategy']): r for r in means}
    common = {m: [d for d in complete if all(lookup[d,s][m] is not None for s in strategies)] for m in fields}
    summary = []
    for s in strategies:
        r = {'strategy':s,'name':NAMES[s]}
        for m in fields:
            vals = [lookup[d,s][m] for d in common[m]]
            r['n_'+m] = len(vals)
            r['mean_'+m] = statistics.mean(vals) if vals else None
            r['sd_datasets_'+m] = statistics.stdev(vals) if len(vals)>1 else None
        summary.append(r)
    write_csv(out / 'summary_for_paper.csv', summary)
    # Primary comparison family: matched-sampling T1 vs T2-T5, SPS + TC (8 tests).
    # Secondary implementation contrasts: T0 vs T1-T5, SPS + TC (10 tests).
    # Separate internal metrics: exploratory; no inferential runtime claims.
    tests = []
    for family, base, alternatives, metrics in (
        ('primary_reference', 'T1', ['T2','T3','T4','T5'], ['SPS','TC']),
        ('secondary_original_reference', 'T0', ['T1','T2','T3','T4','T5'], ['SPS','TC']),
        ('exploratory_internal', 'T1', ['T2','T3','T4','T5'], ['SP','CS','U']),
    ):
        family_rows = []
        for alt in alternatives:
            if base not in strategies or alt not in strategies:
                continue
            for m in metrics:
                ds = common[m]
                diffs = [(lookup[d,base][m]-lookup[d,alt][m]) * (-1 if m=='U' else 1) for d in ds]
                p, rb, nn, method = exact_signed_rank(diffs) if diffs else (None,None,0,'no_data')
                rounded = np.round(diffs,12)
                family_rows.append(dict(family=family, comparison=f'{base} vs {alt}', metric=m,
                    n_datasets=len(ds), nonzero_pairs=nn, mean_difference=statistics.mean(diffs) if diffs else None,
                    wins=int((rounded>0).sum()), ties=int((rounded==0).sum()), losses=int((rounded<0).sum()),
                    raw_p=p, rank_biserial=rb, method=method))
        # Include non-estimable planned tests as p=1 for multiplicity, but report NA.
        adjusted = holm([r['raw_p'] if r['raw_p'] is not None else 1. for r in family_rows])
        for r,p in zip(family_rows,adjusted):
            r['holm_p'] = p if r['raw_p'] is not None else None
            r['significant_0_05'] = p <= .05 if r['raw_p'] is not None else None
        tests.extend(family_rows)
    write_csv(out / 'paired_tests_holm.csv', tests)
    return complete


def run_experiment(manifest, adapter, out, seeds, strategies=STRATEGIES, engine_version=ENGINE_VERSION):
    if engine_version.startswith('REPLACE_'):
        raise RuntimeError('Set ENGINE_VERSION to the actual local code revision in the user settings')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'alignments').mkdir(exist_ok=True)
    (out / 'checkpoints').mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(out/'run.log',encoding='utf-8')])
    entries = read_manifest(manifest)
    # Preflight all dataset/reference files before starting expensive runs.
    prepared = []
    for item in entries:
        seed = read_fasta(item['seed_fasta']); ids = list(seed); rows = list(seed.values())
        rows = check_rows(rows, rows, item['alphabet'])
        ref = ordered_reference(read_fasta(item['reference_fasta']), ids, rows, item['alphabet']) if item['reference_fasta'] else None
        core = read_core(item['core_columns'], len(ref[0])) if ref else None
        prepared.append((item, ids, rows, ref, core))
    module = load_adapter(adapter)
    fingerprint = dict(engine_version=engine_version, harness_sha256=sha(__file__), adapter_sha256=sha(adapter),
                       seeds=list(seeds), strategies=list(strategies), settings=SETTINGS,
                       manifest_sha256=sha(manifest), datasets=[dict(dataset=x['dataset'], alphabet=x['alphabet'],
                         seed_sha256=sha(x['seed_fasta']), reference_sha256=sha(x['reference_fasta']) if x['reference_fasta'] else None,
                         core_sha256=sha(x['core_columns']) if x['core_columns'] else None) for x in entries],
                       python=sys.version, numpy=np.__version__)
    meta = out/'experiment.json'
    if meta.exists() and json.loads(meta.read_text()) != fingerprint:
        raise RuntimeError('Settings/code/data differ from existing results. Use a NEW output folder.')
    json_write(meta, fingerprint)
    all_results = []
    baseline = []
    for item,ids,seed_rows,ref,core in prepared:
        d = item['dataset']; alphabet = item['alphabet']
        b = reference_scores(seed_rows,ref,core) if ref else {'SPS':None,'TC':None}
        baseline.append(dict(dataset=d, **b))
        for seed in seeds:
            order = list(strategies)
            random.Random(stable_seed(d,seed,'execution_order')).shuffle(order)
            run_seed = stable_seed(d,seed,'engine') # same seed across strategies
            for s in order:
                key = f'{d}__{s}__{seed}'
                checkpoint = out/'checkpoints'/f'{key}.json'
                fasta_out = out/'alignments'/f'{key}.fasta'
                if checkpoint.exists():
                    old = json.loads(checkpoint.read_text())
                    if old.get('status')=='ok' and fasta_out.exists() and old.get('alignment_sha256')==sha(fasta_out):
                        all_results.append(old); continue
                result = dict(dataset=d,strategy=s,name=NAMES[s],seed=seed,engine_seed=run_seed,status='failed')
                logging.info('%s seed=%s %s',d,seed,s)
                try:
                    seed_all(run_seed)
                    selector = None if s=='T0' else TargetSelector(s,alphabet,stable_seed(d,seed,'target'))
                    start = time.perf_counter()
                    answer = module.refine(list(seed_rows), seed=run_seed, selector=selector,
                                           settings=dict(SETTINGS), alphabet=alphabet)
                    elapsed = time.perf_counter()-start
                    # Required instrumentation from engine, not inferred from budgets.
                    for field in ('rows','SP','CS','U','steps','candidate_evaluations'):
                        if field not in answer:
                            raise KeyError(f'Adapter missing {field}')
                    pred = check_rows(answer['rows'],seed_rows,alphabet)
                    vals = {m:float(answer[m]) for m in ('SP','CS','U')}
                    if not all(math.isfinite(x) for x in vals.values()):
                        raise ValueError('Nonfinite internal metric')
                    if not 0 <= vals['CS'] <= 1:
                        raise ValueError('CS outside [0,1]')
                    if not -1e-12 <= vals['U'] <= math.log(4)+1e-10:
                        logging.warning('Entropy outside manuscript natural-log canonical range: %s %s',key,vals['U'])
                    for k in ('steps','candidate_evaluations'):
                        v = answer[k]
                        if int(v)!=v or v<0:
                            raise ValueError(f'Invalid measured {k}: {v}')
                    if answer['steps'] > SETTINGS['nominal_steps']:
                        raise ValueError('Measured step count exceeds nominal budget')
                    if selector is not None and not selector.calls:
                        raise RuntimeError('Non-native strategy never called selector; experiment invalid')
                    refvals = reference_scores(pred,ref,core) if ref else {'SPS':None,'TC':None}
                    write_fasta(fasta_out,ids,pred)
                    result.update(vals,**refvals,runtime_s=elapsed,steps=int(answer['steps']),
                                  candidate_evaluations=int(answer['candidate_evaluations']),
                                  target_calls=selector.calls if selector else (int(answer['target_calls']) if answer.get('target_calls') is not None else None),
                                  empty_target_calls=selector.empty if selector else (int(answer['empty_target_calls']) if answer.get('empty_target_calls') is not None else None),
                                  mean_eligible_pool=(selector.column_count_sum/selector.calls) if selector and selector.calls else None,
                                  seed_length=len(seed_rows[0]), output_length=len(pred[0]),
                                  entropy_bound_ok=bool(-1e-12<=vals['U']<=math.log(4)+1e-10),
                                  alignment_sha256=sha(fasta_out),status='ok')
                except Exception as exc:
                    result['error']=str(exc)
                    logging.error('%s failed\n%s',key,traceback.format_exc())
                    # No failed run is silently replaced by the seed or a zero score.
                json_write(checkpoint,result)
                all_results.append(result)
                write_csv(out/'run_results.csv',all_results)
    write_csv(out/'run_results.csv',all_results)
    write_csv(out/'seed_reference_scores.csv',baseline)
    complete = summarize(all_results,out,seeds,strategies)
    failed=sum(r['status']!='ok' for r in all_results)
    logging.info('Finished: %s/%s complete datasets, %s failed runs. See coverage.csv.',len(complete),len(entries),failed)
    if failed or len(complete)!=len(entries):
        logging.warning('Incomplete blocks excluded; do not report a final comparison until resolved.')
    return all_results


def self_test():
    import tempfile
    a=['AC-GT','ATCG-','AC-GT']
    e,sc=column_scores(a)
    assert list(e)==[0,1,3,4]
    assert abs(sc['T2'][1]-2/3)<1e-12
    assert abs(sc['T1'][1]-(-2/3*math.log(2/3)-1/3*math.log(1/3)))<1e-12
    assert sc['T3'][0]==-6
    assert abs(sc['T4'][4]-2/3)<1e-12
    for s in STRATEGIES[1:]:
        idx,p=ranked_distribution(a,s)
        assert len(idx)==4 and np.isclose(p.sum(),1) and (p>0).all()
    idx,p=ranked_distribution(['A-','-C'],'T1')
    assert len(idx)==len(p)==0
    perfect=reference_scores(a,a)
    assert perfect['SPS']==perfect['TC']==1
    r=reference_scores(['AC-','A-C'],['AC-','AC-'])
    assert r['SPS']==.5 and r['TC']==.5
    assert reference_scores(['AC-','A-C'],['AC-','AC-'],{0})['SPS']==1
    try: check_rows(['AC--GT','AT-CG-','AC--GT'],a,'ACGT')
    except ValueError: pass
    else: raise AssertionError('width validation failed')
    assert exact_signed_rank([1,2,3,4,5,6])[:3]==(.03125,1.,6)
    assert exact_signed_rank([0,0])[:3]==(1.,0.,0)
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])
    # Exercise complete-block aggregation with artificial, clearly labeled data.
    with tempfile.TemporaryDirectory() as t:
        rows=[]
        for d in ('synthetic_a','synthetic_b'):
            for s in STRATEGIES:
                for seed in (42,43):
                    rows.append(dict(dataset=d,strategy=s,seed=seed,status='ok',SP=1,CS=.5,U=.5,SPS=.5,TC=.5,runtime_s=1,steps=1,candidate_evaluations=1))
        assert len(summarize(rows,Path(t),(42,43)))==2
        rows.pop()
        assert summarize(rows,Path(t),(42,43))==['synthetic_a']
    print('SELF-TEST PASSED: targeting, SPS/TC, validity, exact tests, Holm, complete-block aggregation.')
    print('No original UARL-Align training or biological benchmark was executed.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--manifest',type=Path,default=MANIFEST)
    p.add_argument('--adapter',type=Path,default=ADAPTER)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--engine-version',default=ENGINE_VERSION)
    args=p.parse_args()
    if args.self_test:
        self_test()
    else:
        run_experiment(args.manifest,args.adapter,args.output,SEEDS,engine_version=args.engine_version)
