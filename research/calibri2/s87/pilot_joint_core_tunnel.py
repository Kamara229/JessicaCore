"""S87: bounded real-MPS joint TRAIN of paid CB59 core dictionaries and internal tunnel.

Scientific feasibility pilot; no model promotion, no independent QA/test,
no FP32-pretrained teacher, no new LIVE service. A saved prototype is NOT
an accepted Calibri version until 456 TRAIN retention, full CPU/MPS parity,
speed, and a new preregistered independent evaluation have passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct
import time
import zlib

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from binary_geometry_v64 import MODEL, MODEL_SHA
from direct_codebook_v59 import CB59
from calibri2.s0.bootstrap import build_config
from calibri2.s0.train import create_small_paid_model
from calibri2.s56 import paid_first_token_rank2_while_preserving_s54 as s56
from calibri2.s8.broad_replay import SOURCE_BYTES, SOURCE_PARAMS, MODEL_SPEC
from calibri2.s30 import matched_dense_fp32_train as s30
from calibri2.s65 import train_only_new_rank116_and_guard_old as s65
from calibri2.s78 import mps_36m_feature_cached_late_rank16_restoration as s78
from calibri2.s82 import real_mps_generic_token_context_copy as s82
from calibri2.s87.internal_green_tunnel import (
    IntegratedGreenTunnel, select_paid_core_codebooks, joint_train_step)
from calibri2.s87.chatgpt_authored_train import build_chatgpt_train
from v185.codec import replace_discrete

SEED = 870087
TUNNEL_LAYERS = (3, 9)
TUNNEL_RANK = 8
MIN_TRAIN_STEPS = 1
MAX_TRAIN_STEPS = 2
MAX_BPP = 0.7


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def lossless_cb61(new_cb59: bytes):
    """Rebuild CB61ZL01 from changed source; old S61 encoder pins original SHA."""
    header = struct.Struct("<8sQI32s")
    packed = header.pack(b"CB61ZL01", len(new_cb59),
                         zlib.crc32(new_cb59), hashlib.sha256(new_cb59).digest())
    packed += zlib.compress(new_cb59, 6)
    expected_len, expected_crc, expected_sha = header.unpack_from(packed)[1:]
    restored = zlib.decompress(packed[header.size:])
    if (restored != new_cb59 or len(restored) != expected_len or
            zlib.crc32(restored) != expected_crc or sha(restored) != expected_sha.hex()):
        raise AssertionError("Changed physically packed CB59 not exactly recoverable")
    return packed


def _pointer(weights):
    ptr = s82.GenericContextPointer()
    ptr.load_state_dict({k.removeprefix("generic_pointer."): v for k, v in
                         weights.items() if k.startswith("generic_pointer.")},
                        strict=True)
    return ptr.eval().requires_grad_(False)


def _original_cpu(model, sources, weights, tok, question, ptr):
    first, later = s78.controllers(weights)
    first.eval().requires_grad_(False)
    later.eval().requires_grad_(False)
    head = model.lm_head.source().detach().cpu().contiguous()
    return s82.full_cpu_generate(model, sources, first, later,
                                 head, tok, question, ptr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("original_cb59", type=Path)
    p.add_argument("original_cb61", type=Path)
    p.add_argument("S82_controller", type=Path)
    p.add_argument("S82_paid_manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=1)
    a = p.parse_args()
    if not MIN_TRAIN_STEPS <= a.steps <= MAX_TRAIN_STEPS:
        raise ValueError("Bounded S87 feasibility TRAIN only")
    if not torch.backends.mps.is_available():
        raise RuntimeError("S87 requires REAL Apple Silicon MPS GPU")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    raw = a.original_cb59.read_bytes()
    source = a.original_cb61.read_bytes()
    old_side = a.S82_controller.read_bytes()
    old_manifest = json.loads(a.S82_paid_manifest.read_text())
    if (len(raw) != SOURCE_BYTES or sha(raw) != s65.S45_SHA or
            sha(source) != old_manifest["original_S61_physically_compressed_source_SHA256"] or
            sha(old_side) != old_manifest["S82_full_new_controller_SHA256"] or
            int(old_manifest["all_inclusive_physical_bytes"]) !=
            len(source)+len(old_side)+a.S82_paid_manifest.stat().st_size or
            float(old_manifest["all_inclusive_bpp"]) > MAX_BPP):
        raise AssertionError("Immutable S82 paid source/controller provenance mismatch")
    weights = load_file(str(a.S82_controller))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_SHA)
    s30.TOK = tok
    pairs = s30.make_training_pairs(tok)
    new_pairs, _ = s82.newly_authored_train(tok)
    # Only previously authorized TRAIN data. Do not load any inspected QA.
    old_rows = [pairs[i][side] for i in (0, 1) for side in ("left", "right")]
    new_rows = [new_pairs[i][side] for i in (0, 1) for side in ("left", "right")]
    cpu, cpu_src = create_small_paid_model(CB59(raw), build_config(MODEL_SPEC))
    cpu.eval().requires_grad_(False)
    ptr = _pointer(weights)
    before = {i: _original_cpu(cpu, cpu_src, weights, tok, r["question"], ptr)
              for i, r in enumerate(old_rows+new_rows)}
    # Establish immutable full-answer protection from the authorized cohort.
    from calibri2.s87.guard_all_456_full_cpu import families
    protected = {}
    cohort_baseline = {}
    cohort_ids = set()
    baseline_start = time.perf_counter()
    for family, family_pairs in families(tok).items():
        for pair in family_pairs:
            for side in ("left", "right"):
                row = pair[side]
                identity = (family, pair["pair_id"], side)
                if identity in cohort_ids:
                    raise AssertionError("Duplicate TRAIN identity")
                cohort_ids.add(identity)
                gold = tok.encode(row["answer"], add_special_tokens=False) + [tok.eos_token_id]
                actual = _original_cpu(cpu, cpu_src, weights, tok, row["question"], ptr)
                cohort_baseline[identity] = (row["question"], actual)
                if actual == gold:
                    protected[identity] = {
                        "question": row["question"],
                        "answer": row["answer"],
                        "gold_ids": gold,
                    }
    if len(cohort_ids) != 456 or not protected:
        raise AssertionError("Invalid protected TRAIN baseline")
    print(json.dumps({"event":"S87_FULL_REPLAY_BASELINE", "identities":len(cohort_ids),
                      "protected_full":len(protected),
                      "seconds":time.perf_counter()-baseline_start}), flush=True)

    # ChatGPT is the sole author/teacher for this new TRAIN-only material.
    # No FP32-135M response, logit, probability, hidden state, score or
    # pseudo-label enters this corpus or the objective.
    chatgpt_train = build_chatgpt_train(tok, max_new_tokens=s56.MAX_NEW)
    new_training_examples = [
        (row["question"], row["answer"]) for row in chatgpt_train
    ]
    protected_replay_examples = [
        (record["question"], record["answer"])
        for _identity, record in sorted(protected.items())
    ]
    new_question_set = {row["question"] for row in chatgpt_train}
    replay_question_set = {question for question, _answer in protected_replay_examples}
    if len(new_training_examples) != 64 or len(protected_replay_examples) != len(protected):
        raise AssertionError("S87 new TRAIN or protected replay cohort is incomplete")
    if new_question_set & replay_question_set:
        raise AssertionError("New ChatGPT TRAIN prompts overlap protected replay")
    new_train_before = {}
    for row in chatgpt_train:
        new_train_before[row["train_id"]] = _original_cpu(
            cpu, cpu_src, weights, tok, row["question"], ptr)
    new_train_payload_sha = sha(json.dumps(
        chatgpt_train, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8"))
    protected_identity_sha = sha(json.dumps(
        [list(identity) for identity in sorted(protected)],
        ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    print(json.dumps({
        "event": "S87_CHATGPT_TRAIN_AND_PROTECTED_REPLAY_READY",
        "new_chatgpt_full_response_rows": len(new_training_examples),
        "new_tasks": len({row["task_id"] for row in chatgpt_train}),
        "formulations_per_task": 4,
        "protected_full_replay_rows": len(protected_replay_examples),
        "protected_identity_sha256": protected_identity_sha,
        "new_train_material_sha256": new_train_payload_sha,
        "FP32_135M_teacher_used": False,
    }), flush=True)
    integrated_cpu = IntegratedGreenTunnel(layers=TUNNEL_LAYERS,
                                            rank=TUNNEL_RANK).eval()
    integrated_cpu.install(cpu)
    # Count actual adapter forward invocations, not just identical outputs from
    # an accidentally bypassed inference path. Every target layer must run.
    zero_forward_calls = {layer: 0 for layer in TUNNEL_LAYERS}
    zero_handles = []
    for layer in TUNNEL_LAYERS:
        def count_zero(_module, _inputs, _output, *, layer_id=layer):
            zero_forward_calls[layer_id] += 1
        zero_handles.append(integrated_cpu.blocks[str(layer)].register_forward_hook(count_zero))
    try:
        unchanged = {i: _original_cpu(cpu, cpu_src, weights, tok, r["question"], ptr)
                     for i, r in enumerate(old_rows+new_rows)}
        for identity, (question, expected_ids) in cohort_baseline.items():
            actual = _original_cpu(cpu, cpu_src, weights, tok, question, ptr)
            if actual != expected_ids:
                raise AssertionError(f"Zero-init full TRAIN identity regression: {identity}")
        unchanged_new_train = {
            row["train_id"]: _original_cpu(cpu, cpu_src, weights, tok, row["question"], ptr)
            for row in chatgpt_train
        }
    finally:
        for handle in zero_handles:
            handle.remove()
    if before != unchanged:
        raise AssertionError("Zero-initialized internal tunnel modified old S82 outputs")
    if new_train_before != unchanged_new_train:
        raise AssertionError("Zero-initialized internal tunnel changed ChatGPT TRAIN outputs")
    if any(count == 0 for count in zero_forward_calls.values()):
        raise AssertionError(f"Integrated Green Tunnel was bypassed: {zero_forward_calls}")
    integrated_cpu.uninstall()
    del cpu, cpu_src

    student, sources = create_small_paid_model(CB59(raw), build_config(MODEL_SPEC))
    student.to("mps").eval().requires_grad_(False)
    inner = IntegratedGreenTunnel(layers=TUNNEL_LAYERS, rank=TUNNEL_RANK).to("mps")
    inner.install(student)
    paid_core = select_paid_core_codebooks(sources, TUNNEL_LAYERS)
    # Conservative joint step: shared codebook centroids affect many weights.
    # Keep the tunnel learning rate unchanged and reduce core displacement.
    core_lr, tunnel_lr = 0.00005, 0.0005
    optimizer = torch.optim.Adam([
        {"params": [src.centroids for src in paid_core.values()], "lr": core_lr},
        {"params": list(inner.parameters()), "lr": tunnel_lr},
    ])
    steps = []
    rejected_steps = []
    for step in range(a.steps):
        # Every step sees all 64 ChatGPT-authored complete-sentence targets
        # and the exact baseline-correct 456-TRAIN replay identities.
        examples = new_training_examples
        replay_examples = protected_replay_examples

        # Repack and replay the actual compact CPU candidate after each update.
        # Any identity regression rejects this Adam step and rolls back both
        # the paid centroids and Adam moments.
        def pilot_post_step_guard():
            from v176.operators import clear
            clear(sources)
            candidate, _ = replace_discrete(CB59(raw), sources, strict=False)
            if len(candidate) != SOURCE_BYTES or CB59(candidate).hash() != sha(candidate):
                raise AssertionError("Transactional CB59 candidate integrity failed")
            cpu_probe, probe_sources = create_small_paid_model(
                CB59(candidate), build_config(MODEL_SPEC))
            cpu_probe.eval().requires_grad_(False)
            probe_inner = IntegratedGreenTunnel(
                layers=TUNNEL_LAYERS, rank=TUNNEL_RANK).eval()
            probe_inner.load_state_dict({k: v.detach().cpu().contiguous()
                                         for k, v in inner.state_dict().items()},
                                        strict=True)
            probe_inner.install(cpu_probe)
            try:
                for i, row in enumerate(old_rows + new_rows):
                    gold = tok.encode(row["answer"], add_special_tokens=False) + [tok.eos_token_id]
                    previous = before[i]
                    actual = _original_cpu(cpu_probe, probe_sources, weights,
                                           tok, row["question"], ptr)
                    if (previous == gold and actual != gold) or (
                        previous and previous[0] == gold[0] and
                        (not actual or actual[0] != gold[0])
                    ):
                        raise AssertionError(
                            f"Transactional pilot TRAIN identity regression at row {i}")
                # Protect every baseline-correct new TRAIN answer within the
                # same transaction, not only after the final accepted step.
                for row in chatgpt_train:
                    gold = tok.encode(row["answer"], add_special_tokens=False) + [tok.eos_token_id]
                    if new_train_before[row["train_id"]] != gold:
                        continue
                    actual = _original_cpu(cpu_probe, probe_sources, weights,
                                           tok, row["question"], ptr)
                    if actual != gold:
                        raise AssertionError(
                            f"Protected ChatGPT TRAIN regression: {row['train_id']}")
                replay_start = time.perf_counter()
                for identity, record in protected.items():
                    actual = _original_cpu(
                        cpu_probe, probe_sources, weights, tok,
                        record["question"], ptr)
                    if actual != record["gold_ids"]:
                        raise AssertionError(f"Protected full TRAIN regression: {identity}")
                print(json.dumps({"event":"S87_TRANSACTION_FULL_REPLAY",
                                  "protected_full":len(protected),
                                  "protected_identity_sha256":protected_identity_sha,
                                  "seconds":time.perf_counter()-replay_start}), flush=True)
            finally:
                probe_inner.uninstall()
                del cpu_probe, probe_sources

        try:
            report = joint_train_step(
                student, sources, inner, paid_core, tok,
                examples, optimizer,
                replay_examples=replay_examples,
                replay_weight=0.5,
                post_step_guard=pilot_post_step_guard,
                require_deep_tunnel_gradients=(step == 1))
        except Exception as exc:
            if not steps:
                raise
            rejection = {
                "step": step + 1,
                "reason": f"{type(exc).__name__}: {exc}",
                "rolled_back_to_last_accepted_state": True,
            }
            rejected_steps.append(rejection)
            print(json.dumps({
                "event": "S87_STEP_REJECTED_KEEP_LAST_ACCEPTED",
                **rejection,
                "accepted_steps": len(steps),
            }), flush=True)
            break
        steps.append(report.__dict__)
        print(json.dumps({
            "event": "S87_REAL_MPS_JOINT_TRAIN_STEP",
            "step": step + 1,
            "new_chatgpt_train_rows": len(examples),
            "protected_replay_rows": len(replay_examples),
            **report.__dict__,
        }), flush=True)
    if not steps:
        raise AssertionError("S87 produced no transactionally accepted MPS step")
    inner.uninstall()
    inner.to("cpu")
    student.to("cpu")
    modified, mutation = replace_discrete(CB59(raw), sources, strict=False)
    if len(modified) != SOURCE_BYTES or CB59(modified).hash() != sha(modified):
        raise AssertionError("Repacked changed paid model failed integrity")
    packed = lossless_cb61(modified)
    packed_path = a.out/"S87_UNACCEPTED_NEW_SOURCE_CB61.s61"
    packed_path.write_bytes(packed)
    if packed_path.read_bytes() != packed:
        raise AssertionError("Changed physical source did not round-trip")

    # Diagnose post-training behavior against the actual serialized CB59
    # CPU source, not the transient GPU training weights. This is a small
    # TRAIN-only safety preflight; it is NOT full 456-prompt acceptance.
    cpu_joint, joint_sources = create_small_paid_model(
        CB59(modified), build_config(MODEL_SPEC))
    cpu_joint.eval().requires_grad_(False)
    joint_inner = IntegratedGreenTunnel(
        layers=TUNNEL_LAYERS, rank=TUNNEL_RANK).eval()
    joint_inner.load_state_dict(inner.state_dict(), strict=True)
    joint_inner.install(cpu_joint)
    cpu_first, cpu_later = s78.controllers(weights)
    cpu_first.eval().requires_grad_(False)
    cpu_later.eval().requires_grad_(False)
    cpu_head = cpu_joint.lm_head.source().detach().cpu().contiguous()
    after_native = {}
    protected_lost_full = []
    protected_lost_first = []
    newly_full = []
    for i, row in enumerate(old_rows + new_rows):
        generated = s82.full_cpu_generate(cpu_joint, joint_sources,
                                          cpu_first, cpu_later, cpu_head,
                                          tok, row["question"], ptr)
        gold = tok.encode(row["answer"], add_special_tokens=False) + [tok.eos_token_id]
        was = before[i]
        prior_full = was == gold
        now_full = generated == gold
        prior_first = bool(was) and was[0] == gold[0]
        now_first = bool(generated) and generated[0] == gold[0]
        if prior_full and not now_full:
            protected_lost_full.append(i)
        if prior_first and not now_first:
            protected_lost_first.append(i)
        if now_full and not prior_full:
            newly_full.append(i)
        after_native[str(i)] = {
            "TRAIN_question_sha256": sha(row["question"].encode()),
            "expected_ids": gold, "original_S82_ids": was,
            "joint_compressed_CPU_ids": generated,
            "original_full": prior_full, "new_full": now_full,
            "original_first": prior_first, "new_first": now_first,
        }

    chatgpt_train_results = []
    for row in chatgpt_train:
        generated = s82.full_cpu_generate(
            cpu_joint, joint_sources, cpu_first, cpu_later, cpu_head,
            tok, row["question"], ptr)
        expected = tok.encode(row["answer"], add_special_tokens=False) + [tok.eos_token_id]
        previous = new_train_before[row["train_id"]]
        chatgpt_train_results.append({
            "train_id": row["train_id"],
            "task_id": row["task_id"],
            "formulation": row["formulation"],
            "question_sha256": sha(row["question"].encode("utf-8")),
            "expected_ids_with_eos": expected,
            "S82_before_ids": previous,
            "joint_compressed_CPU_ids": generated,
            "before_full_correct": previous == expected,
            "after_full_correct": generated == expected,
        })
    chatgpt_train_summary = {
        "rows": len(chatgpt_train_results),
        "tasks": len({row["task_id"] for row in chatgpt_train_results}),
        "formulations_per_task": 4,
        "baseline_full_correct": sum(row["before_full_correct"] for row in chatgpt_train_results),
        "candidate_full_correct": sum(row["after_full_correct"] for row in chatgpt_train_results),
        "gained_full": sum(
            row["after_full_correct"] and not row["before_full_correct"]
            for row in chatgpt_train_results),
        "lost_full": sum(
            row["before_full_correct"] and not row["after_full_correct"]
            for row in chatgpt_train_results),
        "evaluation_split": "TRAIN_ONLY_NOT_INDEPENDENT_QA",
        "fp32_135m_teacher_or_outputs_used": False,
    }
    (a.out/"S87_CHATGPT_TRAIN_FULL_TOKEN_RESULTS.json").write_text(
        json.dumps({
            "dataset_sha256": new_train_payload_sha,
            "summary": chatgpt_train_summary,
            "identities": chatgpt_train_results,
        }, ensure_ascii=False, indent=2))
    joint_inner.uninstall()
    # Fail closed before publishing a prototype: per-identity pilot TRAIN
    # regressions are a rejection, not merely diagnostic report fields.
    # The independent 456-identity CPU audit remains mandatory as well.
    if chatgpt_train_summary["lost_full"]:
        raise AssertionError("S87 lost baseline-correct ChatGPT TRAIN identities")
    if protected_lost_full or protected_lost_first:
        raise AssertionError(
            f"S87 pilot TRAIN regression after physical CB59 serialization: "
            f"lost_full={protected_lost_full}, lost_first={protected_lost_first}")
    side = dict(weights)
    for name, tensor in inner.state_dict().items():
        side["internal_tunnel."+name] = tensor.detach().cpu().contiguous()
    prototype_side = a.out/"S87_UNACCEPTED_JOINT_PROTOTYPE.safetensors"
    save_file(side, str(prototype_side))
    if any(not torch.equal(weights[k], load_file(str(prototype_side))[k])
           for k in weights):
        raise AssertionError("Frozen S82 tensor modified")
    proposed_meta = {
        "stage":"S87_UNACCEPTED_REAL_MPS_JOINT_CORE_AND_INTERNAL_TUNNEL_FEASIBILITY",
        "source_sha256":sha(modified), "source_unchanged_bytes":len(modified),
        "source_CB61_physical_sha256":sha(packed),
        "old_S82_sidecar_sha256":sha(old_side),
        "prototype_sidecar_sha256":sha(prototype_side.read_bytes()),
        "internal_tunnel_rank":TUNNEL_RANK,
        "internal_layers":TUNNEL_LAYERS,
        "trainable_paid_core_operators":list(paid_core),
        "trainable_internal_tunnel_parameters":inner.unique_parameter_count(),
        "original_8_train_outputs_identical_at_zero_initialization":True,
        "zero_init_full_456_train_outputs_identical":True,
        "zero_init_full_train_identity_count":len(cohort_baseline),
        "zero_init_integrated_forward_calls_by_layer":zero_forward_calls,
        "only_previously_authorized_TRAIN":True,
        "all_previous_inspected_QA_permanently_embargoed":True,
        "never_promote_unchecked_candidate":True,
        "GPU_training_real":True,
        "actual_gradients":steps,
        "rejected_steps_after_last_accepted":rejected_steps,
        "chatgpt_authored_new_train_material_sha256":new_train_payload_sha,
        "chatgpt_authored_new_train_rows":len(chatgpt_train),
        "chatgpt_authored_new_train_tasks":len({row["task_id"] for row in chatgpt_train}),
        "chatgpt_authored_formulations_per_task":4,
        "chatgpt_train_full_token_summary":chatgpt_train_summary,
        "protected_full_train_replay_rows":len(protected_replay_examples),
        "protected_full_train_identity_sha256":protected_identity_sha,
        "joint_objective_uses_protected_replay":True,
        "joint_objective_replay_weight":0.5,
        "core_learning_rate":core_lr,
        "internal_tunnel_learning_rate":tunnel_lr,
        "streaming_gradient_accumulation_without_retained_example_graphs":True,
        "FP32_135M_teacher_used":False,
        "FP32_135M_outputs_logits_probabilities_hidden_states_or_scores_used":False,
        "historical_S82_weights_certified_free_of_prior_distillation":False,
        "small_8_TRAIN_actual_serialized_CPU_outputs":after_native,
        "pilot_8_TRAIN_lost_full_correct":protected_lost_full,
        "pilot_8_TRAIN_lost_first_correct":protected_lost_first,
        "pilot_8_TRAIN_new_full_correct":newly_full,
        "pilot_8_TRAIN_guard_passed":not protected_lost_full and not protected_lost_first,
        "physical_cb61_source_file":packed_path.name,
        "native_ALL_456_TRAIN_old_skills_guard_completed":False,
        "full_CPU_vs_GPU_post_training_parity_completed":False,
        "full_CPU_speed_guard_completed":False,
        "independent_QA_completed":False,
        "physical_original_CB59_mutation":mutation,
        "original_S82_was_not_modified":True,
        "main_LIVE_Jessica_Render_Supabase_APK_untouched":True,
    }
    # Account for the EXACT bytes written, including JSON formatting and UTF-8.
    # The manifest contains its own byte count, so solve that fixed point.
    def manifest_bytes():
        return json.dumps(proposed_meta, indent=2, ensure_ascii=False,
                          sort_keys=True).encode("utf-8")
    for _ in range(30):
        manifest = manifest_bytes()
        total = len(packed) + prototype_side.stat().st_size + len(manifest)
        fields = {"physical_source_bytes": len(packed),
                  "full_controller_bytes": prototype_side.stat().st_size,
                  "manifest_bytes": len(manifest),
                  "all_inclusive_physical_bytes": total,
                  "all_inclusive_physical_bpp": f"{8*total/SOURCE_PARAMS:.12f}",
                  "within_0_7_bpp": 8*total/SOURCE_PARAMS <= MAX_BPP}
        if all(proposed_meta.get(k) == v for k, v in fields.items()):
            break
        proposed_meta.update(fields)
    else:
        raise AssertionError("Physical manifest byte-count did not converge")
    manifest = manifest_bytes()
    if (len(manifest) != proposed_meta["manifest_bytes"] or
            len(packed) + prototype_side.stat().st_size + len(manifest) !=
            proposed_meta["all_inclusive_physical_bytes"]):
        raise AssertionError("Physical manifest bytes mismatch")
    if not proposed_meta["within_0_7_bpp"]:
        raise AssertionError("S87 prototype exceeds physical all-in bpp cap")
    result_json = a.out/"S87_UNACCEPTED_JOINT_PHYSICAL_PROTOTYPE_REPORT.json"
    result_json.write_bytes(manifest)
    print(json.dumps({"event":"S87_UNACCEPTED_PROTOTYPE_END",
                      "joint_gradient_steps":len(steps),
                      "physical_bpp":proposed_meta["all_inclusive_physical_bpp"],
                      "within_bpp_limit":proposed_meta["within_0_7_bpp"],
                      "pilot_8_TRAIN_protected_lost_full":len(protected_lost_full),
                      "pilot_8_TRAIN_protected_lost_first":len(protected_lost_first),
                      "pilot_8_TRAIN_new_full":len(newly_full),
                      "candidate_accepted":False}),flush=True)


if __name__ == "__main__":
    main()
