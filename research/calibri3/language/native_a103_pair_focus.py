"""A10.3: TRAIN-only semantic-pair deficit scheduling.

Read-only diagnosis and deterministic single-pair objective weights.
No changes to native runtime, serialized weights or accepted A7.3.
Exact native evaluation must precede any candidate promotion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np


def pair_deficits(native_margin, pairs, target_margin=0.15):
    """Rank failed pairs by total distance to a positive target margin."""
    m = np.asarray(native_margin, dtype=np.float64)
    p = np.asarray(pairs)
    if (m.ndim != 1 or p.ndim != 2 or p.shape[1] != 2
            or not np.issubdtype(p.dtype, np.integer)
            or not len(p) or np.any(p < 0) or np.any(p >= len(m))
            or len(np.unique(p)) != p.size
            or not np.isfinite(m).all()
            or not np.isfinite(target_margin) or target_margin <= 0):
        raise ValueError("invalid native margins or pair indices")
    rows = []
    for a, b in p:
        indices = [int(a), int(b)]
        values = m[indices]
        wrong = values <= 0
        if not wrong.any():
            continue
        deficit = np.where(wrong, target_margin - values, 0.0)
        rows.append(dict(indices=indices, margins=values.tolist(),
                         wrong_indices=[i for i, bad in zip(indices, wrong) if bad],
                         deficit=deficit.tolist(),
                         total_deficit=float(deficit.sum())))
    return sorted(rows, key=lambda x: (x["total_deficit"], len(x["wrong_indices"]),
                                      tuple(x["indices"])))


def focused_margin_weights(native_margin, pairs, pair_indices, target_margin=0.15):
    """A single failed pair receives the direct margin loss; no runtime labels."""
    rows = pair_deficits(native_margin, pairs, target_margin)
    selected = next((r for r in rows if r["indices"] == list(pair_indices)), None)
    if selected is None:
        raise ValueError("target must be one currently failed TRAIN pair")
    weights = np.zeros(len(native_margin), dtype=np.float64)
    weights[selected["wrong_indices"]] = 1.0 / len(selected["wrong_indices"])
    return weights


def exact_focus_gate(before, after, pairs, reserve, target_pair):
    """Reject loss of any previously correct token or failed reserve.

    A pair must cross the actual native top-1 boundary, not just lower CE.
    Other existing gates (generation, cache, storage and holdout) still apply.
    """
    a, b, floor = [np.asarray(x, dtype=np.float64) for x in (before, after, reserve)]
    if (a.ndim != 1 or b.shape != a.shape or floor.shape != a.shape
            or not all(np.isfinite(x).all() for x in (a, b, floor))
            or np.any(floor < 0)):
        raise ValueError("invalid exact-native guard")
    rows = pair_deficits(a, pairs)
    if not any(r["indices"] == list(target_pair) for r in rows):
        raise ValueError("target pair was not failed at baseline")
    p = np.asarray(pairs, dtype=int)
    anchor = a > 0
    target = np.asarray(target_pair, dtype=int)
    lost = int(np.count_nonzero(anchor & (b <= 0)))
    reserve_fail = int(np.count_nonzero(anchor & (b < floor)))
    old_pairs = int(np.count_nonzero((a[p] > 0).all(axis=1)))
    new_pairs = int(np.count_nonzero((b[p] > 0).all(axis=1)))
    return dict(target_complete=bool((b[target] > 0).all()),
                both_before=old_pairs, both_after=new_pairs,
                lost=lost, reserve_fail=reserve_fail,
                eligible=bool((b[target] > 0).all() and new_pairs > old_pairs
                              and lost == 0 and reserve_fail == 0))


def from_a914(report, target_margin=0.15):
    """Extract the immutable A9.13 TRAIN diagnosis, not a holdout."""
    if report.get("stage") != "A9.13" or not report.get("immutable"):
        raise ValueError("expected immutable A9.13 diagnosis")
    pairs = [row["indices"] for row in report["pairs"]]
    if len(pairs) != 24:
        raise ValueError("expected 24 TRAIN pairs")
    margins = np.zeros(max(max(p) for p in pairs) + 1, dtype=np.float64)
    for row in report["pairs"]:
        margins[row["indices"]] = row["margins"]["joint"]
    ranked = pair_deficits(margins, pairs, target_margin)
    if sum(len(r["wrong_indices"]) for r in ranked) != report["summary"]["wrong_first_tokens"]:
        raise ValueError("diagnosis counts disagree")
    return dict(stage="A10.3-diagnosis", source_stage="A9.13",
                source_parent_run=report["parent_run"],
                role_sha=report["role_sha"], target_margin=target_margin,
                pairs_total=len(pairs), failed_pairs=len(ranked),
                wrong_tokens=sum(len(r["wrong_indices"]) for r in ranked),
                ranked=ranked, layer_attribution_measured=False,
                candidate_accepted=False)


def self_test():
    pairs = [[0, 1], [2, 3], [4, 5]]
    before = np.array([.5, -.2, -.8, -.9, .7, .6, .3])
    reserve = np.array([.02, 0, 0, 0, .02, .02, .02])
    ranked = pair_deficits(before, pairs)
    assert [r["indices"] for r in ranked] == pairs[:2]
    assert np.array_equal(focused_margin_weights(before, pairs, pairs[0]),
                          [0, 1, 0, 0, 0, 0, 0])
    assert np.array_equal(focused_margin_weights(before, pairs, pairs[1]),
                          [0, 0, .5, .5, 0, 0, 0])
    after = before.copy()
    after[1] = -.01
    assert not exact_focus_gate(before, after, pairs, reserve, pairs[0])["eligible"]
    after[1] = .15
    assert exact_focus_gate(before, after, pairs, reserve, pairs[0])["eligible"]
    after[6] = .01
    assert exact_focus_gate(before, after, pairs, reserve, pairs[0])["reserve_fail"] == 1
    assert not exact_focus_gate(before, after, pairs, reserve, pairs[0])["eligible"]
    after[6] = -1
    assert exact_focus_gate(before, after, pairs, reserve, pairs[0])["lost"] == 1
    try:
        pair_deficits(before, [[0, 1], [1, 2]])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate token index accepted")
    print("A103_PAIR_FOCUS_SELF_TEST_OK", flush=True)


def main():
    self_test()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = from_a914(json.loads(args.report.read_text(encoding="utf-8")))
    raw = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(raw + "\n", encoding="utf-8")
    print(raw)


if __name__ == "__main__":
    main()
