"""A7.4a: read-only semantic error inventory of the verified A7.3 artifact.
No model execution, fitting, candidate selection or holdout exposure to training.
This is output-level diagnosis, not a causal layer attribution.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

MODES = ("sequential", "parallel")
SPLITS = ("REPLAY", "TRAIN", "COMPOSE", "PARAPHRASE", "AUG", "FRESH", "BIND_TRAIN", "BIND_TEST")
INDEPENDENT = ("COMPOSE", "PARAPHRASE", "FRESH", "BIND_TEST")
PIN = {
    "bank_sha": "001587374d42d979ada9cbb41f6be700f1335a7ab928449b5148f6262d3b7343",
    "gt_sha": "7b61a15bbf17ff4dddf0ea425fae6770ad37e0a55534582a58828a767aea9160",
    "graph_sha": "66b248f66eeb6d3144c7cdd0920dc3d48ad9825875dbc2a23435d57b045a4578",
    "head_sha": "dfcdb6544dfec4035a15f06c4f3297b8dafdac7246726573494299a084f6cfd7",
}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_rows(path, report, mode):
    rows = json.loads(path.read_text())
    indexed = {}
    counts = Counter()
    for r in rows:
        key = r["id"]
        require(key not in indexed, "duplicate row")
        require(r["split"] in SPLITS, "unknown split")
        require(type(r["exact_EOS"]) is bool and type(r["EOS"]) is bool, "bad flags")
        require(r["EOS"] == bool(r["ids"] and r["ids"][-1] == 2), "EOS mismatch")
        require(r["exact_EOS"] == (r["EOS"] and r["answer"] == r["expected"]), "exact mismatch")
        indexed[key] = r
        for scope in (r["split"], r["split"] + "/" + r["task"]):
            counts[scope, "n"] += 1
            counts[scope, "exact_EOS"] += int(r["exact_EOS"])
            counts[scope, "EOS"] += int(r["EOS"])
            counts[scope, "empty"] += int(not r["answer"])
            counts[scope, "invalid_utf8"] += int("\ufffd" in r["answer"])
    require({k[0] for k in counts} == set(report["after"][mode]), "report scopes mismatch")
    for scope, metrics in report["after"][mode].items():
        require(all(counts[scope, k] == v for k, v in metrics.items()), "report counts mismatch")
    return indexed

def binding_inventory(rows, split):
    groups = {}
    for r in rows.values():
        if r["split"] != split:
            continue
        stem, order = r["id"].rsplit("-", 1)
        require(order in ("0", "1"), "bad pair order")
        g = groups.setdefault(stem, {})
        require(order not in g, "duplicate pair")
        g[order] = r
    require(len(groups) == (24 if split == "BIND_TRAIN" else 8), "bad pair count")
    result = Counter()
    for g in groups.values():
        require(set(g) == {"0", "1"}, "incomplete pair")
        a, b = g["0"], g["1"]
        require(a["expected"] == b["expected"], "pair target mismatch")
        n = int(a["exact_EOS"]) + int(b["exact_EOS"])
        result[("neither_exact", "one_exact", "both_exact")[n]] += 1
        result["same_answer"] += int(a["answer"] == b["answer"])
        result["same_wrong_answer"] += int(n == 0 and a["answer"] == b["answer"])
        result["different_answer"] += int(a["answer"] != b["answer"])
    return {"pairs": len(groups), **{k: result[k] for k in ("neither_exact", "one_exact", "both_exact", "same_answer", "same_wrong_answer", "different_answer")}}

def audit(root):
    paths = [root / "A73_REPORT.json", *(root / (m + "_candidate.json") for m in MODES)]
    hashes = {p.name: fingerprint(p) for p in paths}
    report = json.loads(paths[0].read_text())
    require(report["stage"] == "A7.3" and report["accepted_parent"] == "A7.1", "wrong ancestry")
    require(all(report.get(k) == v for k, v in PIN.items()), "wrong model identity in report")
    require(len(report["gates"]) == 19 and all(v is True for v in report["gates"].values()), "gate mismatch")
    require(report["research_promotion_eligible"] is True and report["candidate_accepted"] is False, "unexpected promotion state")
    require(report["bpp"] <= .7, "budget exceeded")
    seq, par = (read_rows(p, report, m) for p, m in zip(paths[1:], MODES))
    require(seq.keys() == par.keys(), "mode IDs mismatch")
    by_split = {}
    for split in SPLITS:
        c = Counter()
        for key, a in seq.items():
            b = par[key]
            require(all(a[k] == b[k] for k in ("split", "task", "q", "expected")), "mode input mismatch")
            if a["split"] != split:
                continue
            c["rows"] += 1
            c["both_exact"] += int(a["exact_EOS"] and b["exact_EOS"])
            c["sequential_only"] += int(a["exact_EOS"] and not b["exact_EOS"])
            c["parallel_only"] += int(b["exact_EOS"] and not a["exact_EOS"])
            c["neither_exact"] += int(not a["exact_EOS"] and not b["exact_EOS"])
            c["same_wrong_answer"] += int(not a["exact_EOS"] and not b["exact_EOS"] and a["answer"] == b["answer"])
            c["same_token_ids"] += int(a["ids"] == b["ids"])
        by_split[split] = {k: c[k] for k in ("rows", "both_exact", "sequential_only", "parallel_only", "neither_exact", "same_wrong_answer", "same_token_ids")}
    require(by_split["REPLAY"]["both_exact"] == 32, "protected replay failure")
    pair_metrics = {mode: {s: binding_inventory(rows, s) for s in ("BIND_TRAIN", "BIND_TEST")}
                    for mode, rows in zip(MODES, (seq, par))}
    require(hashes == {p.name: fingerprint(p) for p in paths}, "input modified")
    return {"stage": "A7.4a", "source_run": 46509263403, "source_stage": "A7.3",
            "source_json_sha256": hashes, "reported_model_identity": PIN,
            "bpp": report["bpp"], "by_split": by_split, "binding": pair_metrics,
            "independent_exact": {m: sum(report["after"][m][s]["exact_EOS"] for s in INDEPENDENT) for m in MODES},
            "independent_n_per_mode": sum(by_split[s]["rows"] for s in INDEPENDENT),
            "training_performed": False, "weights_modified": False, "candidate_accepted": False,
            "limitations": "Existing development data, not a fresh holdout. Output correlation only; no causal layer or role attribution. Model hashes are checked against the source report, not rehashed physical binaries."}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists(), "refusing to overwrite report")
    require(args.source.resolve() not in args.out.resolve().parents, "output must be outside source")
    result = audit(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    args.out.write_text(payload + "\n")
    print("A74A_REPORT", json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)

if __name__ == "__main__":
    main()
