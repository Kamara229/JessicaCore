"""TRAIN-only class confusion metrics for exact native token generation."""
from collections import Counter

def summarize(rows, records):
    expected = {r["q"]: r["answer"] for r in rows}
    assert len(expected) == len(rows)
    assert Counter(expected.values()) == {"а": 16, "м": 16}
    report = {}
    for mode in ("sequential", "parallel"):
        rec = [r for r in records if r["mode"] == mode]
        assert len(rec) == len(expected) and {r["q"] for r in rec} == set(expected)
        confusion = {c: Counter() for c in ("а", "м")}
        exact = Counter()
        for r in rec:
            c = expected[r["q"]]
            assert c == r["expected"] and r["ids"]
            answer = r["answer"] if r["answer"] in ("а", "м") else "other"
            confusion[c][answer] += 1
            exact[c] += int(answer == c and r["ids"][-1] == 2)
        report[mode] = {"exact_EOS_by_class": dict(exact),
                        "confusion": {k: dict(v) for k,v in confusion.items()}}
    return report
