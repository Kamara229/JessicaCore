"""A8 preparation: coordinated physical code groups, not one move per matrix.

Rank only TRAIN gradients. No inference changes or dense master weights.
All candidate sets need exact native validation before acceptance.
"""
import numpy as np


def group_sets(moves, slack, budgets=(4, 8, 16, 32), width=12):
    """Beam over unique physical groups; allow several groups per matrix.

    Two rankings retain compensating and conservative candidates.
    The input pool must be bounded by the caller before beam expansion.
    """
    assert width >= 2 and budgets and min(budgets) > 0
    slack = np.maximum(np.asarray(slack, dtype=np.float64), 0.)
    assert slack.ndim == 1 and np.isfinite(slack).all()
    if not moves:
        return {}
    keys = [(m['matrix'], m['group']) for m in moves]
    loss = np.asarray([m['predicted'] for m in moves], dtype=np.float64)
    cost = np.asarray([m['guard_cost'] for m in moves], dtype=np.float64)
    dm = np.asarray([m['individual_margin_delta'] for m in moves], dtype=np.float64)
    assert dm.shape == (len(moves), len(slack))
    assert np.isfinite(dm).all() and np.isfinite(loss).all() and np.isfinite(cost).all()

    def rank(row, conservative):
        ids, _, l, c, d = row
        deficit = np.maximum(-d - .25 * slack, 0.) / (slack + .001)
        risk = float(deficit.sum())
        objective = float(l + 2. * max(c, 0.) + .001 * risk)
        return (int((deficit > 0).sum()), risk, objective, ids) if conservative else (objective, risk, ids)

    beam = [((), frozenset(), 0., 0., np.zeros_like(slack))]
    result = {}
    for count in range(1, min(max(budgets), len(set(keys))) + 1):
        pool = {}
        for ids, used, l, c, d in beam:
            for j, key in enumerate(keys):
                if key in used:
                    continue
                chosen = tuple(sorted((*ids, j)))
                if chosen not in pool:
                    # Sum in canonical order so the result does not depend
                    # on which previous beam state reached the same set.
                    ix = list(chosen)
                    pool[chosen] = (chosen, used | {key}, float(loss[ix].sum()),
                                    float(cost[ix].sum()), dm[ix].sum(axis=0))
        if not pool:
            break
        objective = sorted(pool.values(), key=lambda row: rank(row, False))[:width]
        guarded = sorted(pool.values(), key=lambda row: rank(row, True))[:width]
        beam = list({row[0]: row for row in objective + guarded}.values())
        if count in budgets:
            result[count] = [[moves[i] for i in row[0]]
                             for row in {r[0]: r for r in (objective[0], guarded[0])}.values()]
    return result


def self_test():
    def move(matrix, group, code, score, margin):
        return dict(matrix=matrix, group=group, new_code=code, predicted=score,
                    guard_cost=0., individual_margin_delta=[margin])
    rows = [move(1, 0, 1, -.4, -.1), move(1, 0, 2, -.3, 0.),
            move(1, 1, 1, -.2, .1), move(2, 0, 1, -.01, 0.)]
    result = group_sets(rows, [.01], budgets=(2, 3))
    assert result == group_sets(rows, [.01], budgets=(2, 3))
    assert set(result) == {2, 3}
    assert [r['matrix'] for r in result[2][0]] == [1, 1]
    for count, variants in result.items():
        for variant in variants:
            assert len(variant) == len({(r['matrix'], r['group']) for r in variant}) == count
    print('A8_GROUP_SELF_TEST_OK')


if __name__ == '__main__':
    self_test()
