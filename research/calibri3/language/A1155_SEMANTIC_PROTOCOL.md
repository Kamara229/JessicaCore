# A11.55-semantic: prompt-invariant role binding, proposed research protocol

## Observed, not a trained candidate
Frozen F55 portable artifact from G55 run 47758411170; all 62 manifest hashes verified before and after. Fresh native trace of 30 existing TRAIN prompts (15 identical role triples in two prompt templates), 32 directed single-role-change negative pairs, 12.953504976999966 seconds. Full output score file SHA identical to prior prompt-pair native score file. Trace SHA256 55a0ffdc702b80e6163a3f77ac994685a56b7d191d1a9e266751318ca11d1082. No changes to weights, no DEV/EXAM, no acceptance.

Bidirectional nearest-neighbor matching of identical role triples across templates by cosine of the last token's hidden state (15 each direction, 30 total). Exploratory leave-one-composition-out analysis: for each query pair, estimate each template mean on the other 14 pairs only, either subtract the corresponding template mean or remove the single mean-difference direction from both sides. No labels or transformations enter the native forward. Other 14 pairs serve as distractor candidates. This is TRAIN-only geometry, not independent generalization or generation evidence.

| Layer | Raw cosine /30 | LOO template centering /30 | LOO shared projection /30 |
|---|---:|---:|---:|
| L1 | 16 | 23 | 20 |
| L2 | 16 | 23 | 24 |
| L6 post-NRA | 14 | 24 | 24 |
| L8 | 14 | 24 | 25 |
| L10 | 11 | 21 | 23 |
| L12 | 8 | 19 | 17 |

At L6 raw matching was 14/30 both before and after NRA; hard-negative wins 19/30 both before and after (pre/post stages 3/4). No evidence that this particular NRA application alone causes prompt-order failure. Small selected TRAIN sample; lexical identity can explain part of retrieval. Centering is a diagnostic only, never a deployment mechanism.

## Hypothesis
Current states contain recoverable information about the same role triple, but prompt-dependent directions compete with it and upper-layer readout fails to use it reliably. Train an explicit role-factorized latent space using existing NRA3/GT/core before adding inference parameters. This is a hypothesis, not proof of semantic understanding.

## Proposed mechanism: role-invariant semantic learning (RISL)
- Auxiliary TRAIN-only shared role heads on L6 and L8/L10 representations (subject/agent, predicate, object/patient). Role annotations from verified TRAIN rows; no labels provided during inference. Avoid forcing identical full hidden states, which also encode necessary surface syntax and instruction details.
- Same meaning, different order/paraphrase => same role-specific representations. Single-role changed => changed role should separate, unchanged roles should remain stable. Include agent/patient reversal with the same lexical inventory and valid Russian inflection in a separately designed TRAIN-only extension. No accidental DEV/EXAM reuse. Pair invariance alone can collapse; use supervised role identity, hard negatives and variance/dispersion checks.
- Shared learned projection, not template-specific offsets at inference. Use small auxiliary projections initially (e.g. 3x32 role dimensions) only during learning. Compare role decoding from frozen L6/L8/L10/L12 with grouped splits by semantic composition; reserve a separate independently preregistered held-out test.
- Connect the auxiliary losses to actual compressed physical core parameters and trainable existing NRA/GT paths; current H55 shadow freezes post-L6 boundary, so cannot update the early semantic path through that graph. A differentiable/validated early path or physically constrained native gradient route is required for NRA training. Do not silently optimize an auxiliary head and call the model improved.
- Matched pilot: base existing objective vs balanced paired prompts vs role-invariant auxiliary objective vs combined sequence feedback. Same budget and parent, only TRAIN; one factor at a time. Full fresh physical forward, cumulative historical reserve, no lost protected positions, both CE nonworsening, native generation in both modes, first-token margin and correct role binding, EOS and exact valid sentences. BPP<=.7 with full serialized accounting. No architecture promotion on probe gains alone.
- Causal diagnostic: interchange selected learned role features on two prompts with a single changed role, compare expected changed token/role and unchanged roles. This is research-only, not a templated inference solution. If existing paths cannot retain/use the learned role signal, consider a compact learned residual semantic memory at L6 after evidence, with separate BPP/CPU assessment.
- Independent held-out sentence generation, including reversed roles and unseen combinations, is necessary before claiming semantic generalization.

Scientific motivation: supervised contrastive positive/contradiction pairs (Gao et al., SimCSE, EMNLP 2021); dynamic and independent role-filler binding (Learning to perform role-filler binding with schematic knowledge, 2021). No copying of model weights or dependence on external LLM. No training performed in this protocol.
