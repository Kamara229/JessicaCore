# CALIBRI–Qwen Kaggle: stage-gated research supervision (v1)

Status: experimental branch only. User and supervising ChatGPT control research direction. Qwen is a local research executor and proposer, not an unrestricted autonomous decision maker. Main CALIBRI research branch and Jessica-Codex are excluded. This document governs new stages; it does not change any already-running job.

## Stage contract

1. Supervisor reviews the prior stage and defines an explicit hypothesis, allowed operations, baseline, resource budget, training/development split, metrics, stop conditions, and acceptance/rejection gates.
2. Qwen reads real local sources, proposes and executes only authorized tools within the stage. Candidate edits and weights stay in Kaggle. Preserve immutable parent with hash checks; never transfer credentials to Qwen. No additional quantization of Qwen or artificial reasoning token cap; resource scheduling may unload/reload the server. No independent new architecture experiment until localization, training, review, persistence and recovery are verified.
3. At stage completion, Qwen produces a structured scientific report based on actual tool outputs. Runner produces a separate machine-generated evidence record. Stop at this boundary, save diagnostic candidates privately when authorized, and release compute. No automatic promotion or next stage from Qwen's decision.
4. Supervising ChatGPT retrieves both records and independently checks logs, metrics, reproducibility, hashes and claims. Explain alternative interpretations, limitations, failures and plausible causes; distinguish hypotheses from demonstrated findings.
5. Present a reasoned recommendation and explicit next-stage proposal to the user. A research-direction change, architecture change, new training hypothesis or promotion requires user approval. Routine execution of an already authorized stage and correction of infrastructure faults may proceed on user instruction to continue. No presumed approval from Qwen's own report.

## Required Qwen stage report

Schema identifier: calibri-qwen-stage-report/v1. JSON object (plus optional human-readable Russian report). Unknown/unmeasured fields must be null and explained, not fabricated.

- stage_id, parent_checkpoint, parent_manifest_sha256, candidate_manifest_sha256 (null if not created), actual_source_revision, run_id, objective, hypothesis, planned_method, actual_method, deviations, status (success/partial/failure/blocked).
- changes: exact relative paths, before/after hashes, changed parameter groups, physical weight format, parameter/byte deltas, reason per change, diff or patch reference; unchanged scope.
- experiment: seeds, tool calls/results, data split identities and counts, steps, LR, optimizer, compute environment, runtime, peak RAM/VRAM, failure/retry history, pinned versions.
- results: measured baseline and candidate values with units, denominators, sample counts, train/dev/held-out labels, delta, comparison method, reference to raw evidence. Include native generation examples (prompt, baseline, candidate, EOS, token counts), retention and loss/gain identities, weighted CE, BPP and exact denominator, CPU throughput and memory when measured. Report missing metrics explicitly. TRAIN improvement alone is not generation quality. No EXAM access during optimization.
- analysis: expected vs actual, observed regressions, failure analysis, confounders, uncertainty, limitations, alternative hypotheses, suggested ablation/control.
- recommendation: reject/rollback, guarded retry, evaluate, or propose promotion; rationale, proposed next test, expected distinguishing evidence, acceptance and stop criteria. Recommendation is advisory only.
- persistence: parent integrity verification, candidate private dataset/version and hashes or null, recovery test status, reproducibility instructions.
- evidence_refs: verified job/report/log/artifact references; no secrets, tokens, private endpoints or hidden model reasoning. Report concise technical rationale, not hidden chain of thought.

## Independent machine evidence

Runner (not Qwen) records executed commands/tool names and sanitized arguments, exits, timing, actual files and SHA-256, native metrics and datasets, runtime environment and gate outcomes. Raw reports are retained where available; evidence and Qwen's interpretation are distinct. Missing evidence is a blocker for strong claims. Do not equate transport success with research success. A claimed hash, metric or tool action is not accepted unless independently verified. Report negative results and failed controls, including partial results. A diagnostic candidate may be saved but never presented as accepted.

## Supervisory analysis and gates

For every completed stage, independently assess (1) hypothesis validity and whether the experiment can distinguish alternatives; (2) actual implementation and protocol compliance; (3) numerical/statistical interpretation and native parity; (4) retention and generalization, including independent generation evaluation; (5) compression <=0.7 BPP, agreed CPU/memory constraints and measurement methodology; (6) reproducibility and candidate lineage; (7) risks/limitations and a prioritized next test. Any lost protected skill, missing required retention gate, missing independent evaluation or unverified candidate blocks promotion. Research-specific performance thresholds must be fixed before measurement. Compare on matched conditions; report cross-platform binary/hash differences without assuming bitwise reproducibility. No full model quality or autonomous research claims from a comment edit or a single optimizer step.

## Immediate application

W12C was launched before this protocol and remains a bounded training/review infrastructure test. Its existing tool report and Qwen JSON review are input to the first supervisory analysis; they are not a complete v1 scientific report. Qwen's recommendation is not executed. Next stages must implement report capture and stop-at-boundary before independent hypotheses are authorized. W13 must verify private candidate persistence/recovery, including trained weights, before first architecture research. The W12B diagnostic candidate is not accepted: train CE improved, correct count unchanged, one previously correct token lost, full legacy guard and independent quality evaluation missing.
