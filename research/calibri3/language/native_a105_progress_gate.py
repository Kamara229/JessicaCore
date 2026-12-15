"""A10.5 research-only staged semantic adaptation.

Partial steps are not accepted model versions. Keep the original TRAIN
anchor and reserve across all transactions; require exact native scoring.
"""
import numpy as np


def progress_gate(origin, current, trial, pairs, reserve, target_pair,
                  *, target_margin=0.15, min_gain=0.01):
    """Allow a strictly improving intermediate state without forgetting."""
    origin, current, trial, reserve = (
        np.asarray(v, dtype=np.float64) for v in (origin, current, trial, reserve))
    p = np.asarray(pairs)
    t = np.asarray(target_pair)
    if (origin.ndim != 1 or not len(origin)
            or any(v.shape != origin.shape for v in (current, trial, reserve))
            or not all(np.isfinite(v).all() for v in (origin,current,trial,reserve))
            or np.any(reserve < 0) or p.ndim != 2 or p.shape[1] != 2
            or not np.issubdtype(p.dtype,np.integer) or not len(p)
            or np.any(p < 0) or np.any(p >= len(origin))
            or len(np.unique(p)) != p.size or t.shape != (2,)
            or not np.issubdtype(t.dtype,np.integer)
            or not any(np.array_equal(row,t) for row in p)
            or not np.isfinite(target_margin) or target_margin <= 0
            or not np.isfinite(min_gain) or min_gain <= 0):
        raise ValueError("invalid A105 native guard inputs")
    wrong = t[origin[t] <= 0]
    if not len(wrong):
        raise ValueError("target must fail at original baseline")
    protected = (origin > 0) | (current > 0)
    # The original reserve never shrinks after a partial transaction.
    lost = int(np.count_nonzero(protected & (trial <= 0)))
    reserve_fail = int(np.count_nonzero(protected & (trial < reserve)))
    original_valid = bool(np.all(current[origin > 0] > 0)
                          and np.all(current[origin > 0] >= reserve[origin > 0]))
    deficits = lambda m: float(np.maximum(0,target_margin-m[wrong]).sum())
    before, after = deficits(current), deficits(trial)
    gain = before - after
    both_before = int(np.count_nonzero((current[p] > 0).all(axis=1)))
    both_after = int(np.count_nonzero((trial[p] > 0).all(axis=1)))
    crossed = bool((trial[t] > 0).all())
    advancing = bool(original_valid and not lost and not reserve_fail
                     and both_after >= both_before and gain >= min_gain
                     and np.all(trial[wrong] >= current[wrong]))
    return dict(target_before=current[t].tolist(), target_after=trial[t].tolist(),
                deficit_before=before, deficit_after=after, gain=gain,
                lost=lost, reserve_fail=reserve_fail, both_before=both_before,
                both_after=both_after, original_valid=original_valid,
                target_complete=crossed, research_step_eligible=advancing,
                candidate_accepted=False)


def self_test():
    origin = np.array([.5,-1.67,.6,.7,.02])
    pairs = [[0,1],[2,3]]
    reserve = np.array([.1,0,.1,.1,.01])
    trial = origin.copy(); trial[1] = -1.1
    assert progress_gate(origin,origin,trial,pairs,reserve,pairs[0])["research_step_eligible"]
    bad=trial.copy(); bad[4]=.005
    assert not progress_gate(origin,origin,bad,pairs,reserve,pairs[0])["research_step_eligible"]
    bad=trial.copy(); bad[0]=-.01
    assert not progress_gate(origin,origin,bad,pairs,reserve,pairs[0])["research_step_eligible"]
    next_trial=trial.copy(); next_trial[1]=.2
    gate=progress_gate(origin,trial,next_trial,pairs,reserve,pairs[0])
    assert gate["research_step_eligible"] and gate["target_complete"]
    assert not gate["candidate_accepted"]
    assert not progress_gate(origin,trial,origin,pairs,reserve,pairs[0])["research_step_eligible"]
    print("A105_PROGRESS_GATE_SELF_TEST_OK",flush=True)


if __name__ == "__main__":
    self_test()
