# V010 preparation only — code-index plasticity

V009 is not validated yet. Do not run full-model V010 or promote any checkpoint until V009 local learning gates and exact physical artifact are inspected. If V009 fails, retain V008/G43 and explicitly resolve V009 before starting a successor.

Historical G02/G04 accepted edits against a single TRAIN first-token loss and computed dense reconstructed weight gradients. V010 proposes sparse alternatives from sampled coordinates using activation and output-gradient pairs. For row r and 8-value group j, compute gradient = scale[r] * sum_t dy[t,r] * x[t,j,:]. Rank code alternatives by dot(gradient, new_center-old_center). This is first-order only; no guarantee of actual improvement.

Required real-model integration: aggregate gradients across multiple TRAIN prompts and causal targets, test full native objective and protected TRAIN replay with actual code edits, rollback on any failed gate, restrict code range to physical active K, bound number of edits and packed bytes, prove exact reload and unchanged parent/other weights. Never use DEV or historical heldout answers to select edits. Compare matched no-index-update baseline. Persist sparse versioned patch or exact repacked native source, measure entire physical payload <=0.7 bpp, not just index payload. No FP32 teacher or production changes. No claim of J7 preservation from the local synthetic test.

Local synthetic test verifies first-order formula, a single accepted edit on a constructed linear target, automatic rollback, exception rollback and version invalidation. This is not evidence of language learning or end-to-end acceleration.
