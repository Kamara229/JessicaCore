# Calibri 3.0 research journal — 2026-12-07

## 2026-12-07 — direct research resumed

Night automation 6b15d2f302a08191874f3c0a7675b312 finished. Its final report did not confirm any new experiment after A11.55f; missing journal and failed connector operations prevented progress. The missing journal was not an architectural blocker.

Last measured F55: run 47686586429, job 146199377005, artifact 16009022679 (sha256:3a800b0a20bb5829d5e83f99d41ebba818d8ea58e761788bd0fc47b569a4c640). Legacy 1054/1232, CE 0.5834334850420149; TRAIN 1186/3784, CE 8.020240756265775; zero prior correct losses and reserve violations; five remaining canonical errors (1944,1957,1959,1960,1965); exact generation 0/6 and 0/24 in each mode. Diagnostic-only; no production promotion.

A11.55g read-only attestation script commit d699ff68337e9bc08cea5bd4fdba4cdc8ed6b5b4; workflow commit 0a2f3d14d2e132a939bacc9bba5537ee47cffcc3. Pinned F55 artifacts and all prior baseline artifacts; verify hashes, physical byte masks, native full legacy and TRAIN metrics, cumulative reserves, BPP with identical executable, and five full-vocabulary error/rival diagnostics. No DEV/EXAM, no weight changes. Launch confirmation pending. Next experiment will be selected from attestation evidence, not from assumptions.

## A11.55g — attestation completed

Run 47758411170, job 146426961910, conclusion success. Physical archive 7,232,156 bytes unchanged in size, 7,837 changed bank bytes vs B55, packed codes unchanged; all four component hashes verified. Recomputed 1054/1232 and 1186/3784, CE 0.5834334850420149 and 8.020240756265775, no historical reserve violations or prior correct losses. BPP 0.6560232709535514 for both F55 and B55 under identical executable accounting. Remaining canonical margins F55: 1944 -11.652119, 1957 -17.037880, 1959 -0.674698, 1960 -2.306942, 1965 -6.595531. Weak legacy 1141 margin 0.020175934 vs reserve 0.02. New correct indices 1845 and 2283 are outside canonical focus. No training or generation measurement in G55.

A11.55h: focus on 1959 (альчик vs ама), weight 12:1 for nearest canonical boundary, preserve all five canonical margins, reinforce legacy 1141 to >=0.025 without relaxing historical reserve, test physical steps .30 and .60 with native multi-rival GT/NRA correction. Full dual guard and actual canonical gain mandatory. Script 7e2ec2ecb6f944fec337eafd4fff878f8d5870c4; workflow a0244b90c7173492afd585cdf703340edf9b803e. No DEV/EXAM or production promotion.

## A11.55h — completed; no candidate

Run 47778315868, job 146490861131, CI success. Physical step .30 and repair .02 passed local guards, weak anchor margin increased to .0252838135, focus 1959 improved from -.674697876 to -.488586426 (27.59% deficit reduction); other four margins improved too. No canonical top1 gain; step .60 infeasible for all four control radii. All candidates rejected before full guard. No new retained weights. F55 remains verified baseline.

A11.55i tests a different causal direction, isolated physical C3L2 slot0 readout rows 52541 (альчик) and 50583 (ама), with frozen F55 core, GT, NRA3, down projection and all slot1. Exact C3P4 derivative using actual native hidden and context, full-vocabulary reconstruction parity for every slot0 TRAIN/REPLAY prefix, all positive slot0 samples protected by 16-rival constraints plus both full weighted CE gradients. If needed append zero rows in existing ABI, max 528 bytes (0.000032 BPP approximately), with native parity and budget <=0.7. Full native guard and target 1959 top1 gain required; no production promotion. Script 4e369839698f30f7b58a1d341c53f464aeaa161c; workflow 0bf56dd34e949ba6f00f3c7de3a9ef51ad73ffd6. This is a diagnostic isolation of readout, not a claim that core learning is unnecessary.
