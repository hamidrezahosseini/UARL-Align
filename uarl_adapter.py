"""Integration template -- connect to the EXACT engine used for Round 2.

This module intentionally refuses to run until the original engine is wired.
Do not replace it with a different RL/EO implementation or set READY blindly.
"""
READY = False


def refine(seed_rows, *, seed, selector, settings, alphabet):
    """Required adapter contract.

    Parameters
    ----------
    seed_rows : list[str]
        Precomputed MAFFT alignment, already in the fixed dataset row order.
        Do not realign, reorder, change the input residues or use a reference.
    seed : int
        Same derived seed for every strategy within one dataset/replicate.
        Initialize all random generators and a fresh policy/optimizer/baseline.
    selector : None or TargetSelector
        None means T0: preserve your original entropy threshold, original
        sampling, fallback, and RNG behavior EXACTLY.
        Otherwise, replace ONLY column selection with selector(current_rows).
        It returns a zero-based column index or None for an empty eligible pool.
        The latter should count as a no-op attempt, not a random fallback.
        If the engine needs a candidate set and probabilities, call
        selector.distribution(current_rows) instead and sample using selector.rng.
        The ranked variants share the same eligibility and selection rule.
        Do not use the target score to replace entropy in state/reward/fitness.
    settings : dict
        episodes=200, steps_per_episode=50, switch_episode=100,
        nominal_steps=10000. Use the same early stopping and mutation schedule.
        Preserve ALL other settings (population, learning rate, scores, etc.).
    alphabet : str
        'ACGT' or 'ACGU'; check actual data, no silent T/U conversion.

    Return
    ------
    dict(rows=best_alignment_rows, SP=float, CS=float, U=float,
         steps=int, candidate_evaluations=int,
         target_calls=int, empty_target_calls=int)

    SP/CS/U must use the exact original evaluator (same as prior tables),
    measured on the returned highest feasible SP alignment, not a reference.
    steps and candidate_evaluations are actual observed counters, not nominal
    settings; candidate_evaluations counts actual candidate fitness evaluations
    (including repeated evaluations, if performed). Native T0 target counters
    are optional but recommended. Keep counting definitions identical.

    Integration outline (pseudocode, NOT an invented API):

        cfg = fresh copy of the ORIGINAL experimental configuration
        initialize a fresh RL policy, optimizer, EMA and all RNGs with seed
        override cfg episode/step/switch settings consistently
        at each original target-selection call:
            if selector is None:
                j = original_column_selector(current_alignment, ...)
            else:
                j = selector(current_alignment)
            if j is None:
                count an attempted step/no-op according to the same loop
                continue using the original no-op handling
            apply ORIGINAL row-wise gap shift around j
            perform original EO candidate evaluation and acceptance
        preserve episode-level REINFORCE updates and early stopping
        return original best feasible alignment and counters/metrics

    The hook must be used at every relevant selection site, including inside
    EO candidate generation, not merely once per episode. If the original
    operator takes multiple targets, keep their number and replacement rules
    unchanged and use the distribution callback for each draw.
    """
    raise NotImplementedError('Connect the exact Round-2 UARL-Align engine first.')
