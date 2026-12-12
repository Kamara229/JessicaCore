# A11.53 — joint native learning, research protocol
Date: 2026-12-05. Status: planned, not trained, not accepted.

## Scope and provenance
Work only on research/calibri3-language-baseline-20261129 in JessicaCore.
Do not modify, merge, or launch the separate Kaggle/Qwen experiment. Do not
change LIVE, Jessica runtime, or Calibri 2.0. Use the existing A10.15 physical
checkpoint and its manifest, not an unaccepted diagnostic head.

A11.51b native CI: https://github.com/Kamara229/JessicaCore/actions/runs/47040392547
Artifact 15690997936. Four arms, two native trials per arm: all preserve
1049/1049 previously correct legacy predictions, zero lost predictions,
zero reserve failures. School TRAIN: 1173 correct, zero gained/lost.
Best trial CE 8.202951352613901, from approximately 8.204240.
This is evidence of guard repair, not evidence of acquired new knowledge.
Core archive SHA256 in A11.51b:
aa9934ea12f89517f05dd06b750acdf0a2c309a637c1674303dab44e25a0f77d
Verify every other file against the A10.15 manifest and the native script.

## Transfer from separate Kaggle experiment
Historical W15R measurements (not re-run here): 12 tasks, 90 prefixes,
129 target predictions, 37 positive margins (slot 0: 36/90, slot 1: 1/39);
0/12 complete answers; six incorrect EOS; CE 8.89513 -> 8.67468.
No causal claim about slot 1, EOS, GT or NRA3 is established. Use these
observations to define independent diagnostics, not to import weights or
select candidates on the Kaggle evaluation examples.

## A11.53a: read-only native attribution and implementation preflight
- Rebuild the exact A10.15 baseline from pinned artifacts; verify hashes,
  vocabulary, denominator and existing native margin-reserve checks.
- Use only existing TRAIN/replay for attribution; keep DEV independent
  and EXAM unopened. Record target rank, signed margin, CE, first wrong
  autoregressive token, premature EOS and exact/role-correct completion.
  Report teacher-forced and autoregressive results separately.
- Separate slot 0 from slot 1. Compare identical prefixes, native
  logits and available boundaries L6-L12; distinguish a missing signal
  from a failed readout. Inspect GT/NRA3 boundaries only where observable.
  Do not fabricate layer attribution from an unavailable trace.
- Audit existing packed-core training/serialization, layer eligibility
  L7-L12, FP16 physical codebook/coordinate changes, actual native forward,
  and gradient connectivity. No weight update in this preflight.

## A11.53b: matched joint pilot, only after preflight
- Compare unchanged baseline, head-only, upper-core-only, and upper-core
  plus head on identical TRAIN samples and matched training budgets/seeds.
  Keep lower layers, GT/NRA3/role/tokenizer/context fixed initially.
- Use positive targets, valid contrastive examples, protected replay;
  measure conflicting gradients before selecting a projection or a
  guarded update. Check that serialization actually changes the intended
  physical weights, and re-evaluate native logits after serialization.
- Check every protected legacy positive margin with the original reserve
  rule. Reject any lost legacy predictions or reserve violations; no
  silent changes to frozen modules. BPP <= 0.7 with the same denominator
  and complete serialized footprint. Record CPU/RAM against baseline.
- A CE decrease alone is insufficient. Report new correct target tokens
  and full generated answers, role errors, EOS and legacy regression.
  Require independent DEV evidence before accepting a new checkpoint;
  no promotion to LIVE. Report negative outcomes as such.

This protocol is a research decision record; it contains no newly
measured results and is not an executable training or CI workflow.
