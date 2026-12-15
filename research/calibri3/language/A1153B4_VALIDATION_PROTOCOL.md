# A11.53b.4 — pre-registered independent candidate validation

Recorded while A11.53b.3 run 47507397629 is still in progress. This document does not start training or access DEV predictions. It does not declare a candidate.

## Evidence available before validation
A10.15: 1049/1232 legacy correct; 1173/3784 school TRAIN correct; weighted CE 8.204240399846253; 0/24 exact generations in each decoding mode. A11.53b.2 core-only: 1051 legacy correct (all 1049 retained), 1177 school correct (10 gained, 6 lost), CE 8.113194235315296, 0/24 exact in each mode. The B2 weights are not eligible for the proposed dual-retention gate.

## Entry gate
Only a B3 diagnostic bank from its completed run with verified SHA256, scope L8/L10 FFN physical codebook/scales, unchanged packed indices, byte length, original head and all other plans may enter. Require native full legacy and full school reports, no old correct token lost, no reserve failure on either set, at least one newly correct school target, no school CE increase, legacy CE no worse than A10.15, BPP <= 0.7. Recheck all gates in independent evaluation; do not reconstruct an unverified candidate from rounded text metrics. If no eligible artifact exists, do not access DEV scores.

## Matched evaluation, no optimizer
Evaluate fixed A10.15 and the one preselected B3 artifact on the same runner, tokenizer, physical head, role plan, context readout, environment and native executable. Check fixed DEV corpus SHA256 from school(): 8da06868e8188c81eb116a6b17d838809c3e06187b38b5f21fb68476b29234de, 48 examples. DEV is a small synthetic held-out prompt/composition split, not broad language proficiency or a fully unseen vocabulary split. Never fit, select multiple candidates, choose thresholds, or change weights from these scores. EXAM remains unopened.

Report separately by level and slot: canonical teacher-forced target count, correct, gained/lost, weighted CE, first-token accuracy, rank and margin, erroneous EOS on non-EOS targets. Slot1 only at actual even block starts. Report generation on all 48 rows in sequential and parallel modes: exact canonical, exact accepted alternatives with terminating EOS, first divergent token, cap hits, EOS, actual answers. Preserve raw outputs. Accepted string equality is a benchmark metric, not proof of correct semantic roles; alternative word orders require morphological review before making a semantic claim. Do not silently add accepted variants during scoring.

Report candidate bytes, BPP with identical denominator and executable, native runtime and peak RSS, SHA256 for all immutable inputs. Report both absolute scores and paired deltas. Do not claim generalization from TRAIN alone or claim fluent speech from token accuracy.

## Decision
If dual retention passes but DEV remains weak, report the candidate as TRAIN-only diagnostic evidence; no release or promotion. If DEV improves, require repeatable retention and an independent wider generalization evaluation before any production change. If no candidate meets entry gate, revise only TRAIN-side acquisition/guard design; leave DEV unopened. Any later tuning informed by DEV consumes that split and requires a fresh holdout for final attestation.

Kaggle repository/model, Jessica deployment and independent Calibri 2.0 training remain outside the scope.
