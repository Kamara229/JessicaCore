"""A10.3: read-only per-layer semantic-margin sensitivity on TRAIN pairs.

Uses the validated A6.5 differentiable tail and exact native reference.
Sensitivity is a local diagnostic, not proof of causal loss or promotion.
No persistent dense weights, parameter updates, or runtime changes.
"""
import numpy as np
import torch

from .native_a65_nra_gradient import build_tail
from .native_a62_two_layer_grad import late_trace
from .native_nra_projector_torch import Projector
from .native_nra_joint_torch import Joint
from .native_a103_pair_focus import pair_deficits
from .native_a61_joint_learning import score_rows


def _metrics(h, grad):
    a, g = h.detach().double(), grad.detach().double()
    return dict(state_rms=float(a.square().mean().sqrt()),
                grad_rms=float(g.square().mean().sqrt()),
                relative_margin_sensitivity=float(a.norm()*g.norm()),
                last_grad_norm=float(g[-1].norm()))


def diagnose(plans, recipe, warm, copy, prefixes, samples, pairs,
             early, native, independent_roles):
    """Report one row for each erroneous first token, and each layer boundary.

    The caller must supply TRAIN-only pairs and a matching native reference
    with the same frozen role plan; no evaluation or holdout labels are used.
    """
    if len(early) != len(prefixes) or len(native) != len(prefixes):
        raise ValueError("unmatched prefix references")
    _, margins = score_rows(native, samples)
    ranked = pair_deficits(margins, pairs)
    projector = Projector(plans[5])
    joint = Joint(plans)
    layers, model = build_tail(plans, recipe, warm, copy)
    assert len(layers) == 6
    for module in (projector, joint, model, independent_roles, *layers):
        for p in module.parameters():
            p.requires_grad_(False)
    rows = []
    for pair in ranked:
        for j in pair["wrong_indices"]:
            i, slot, target, _ = samples[j]
            if slot != 0:
                raise ValueError("expected first-token TRAIN sample")
            eh, ec = [torch.from_numpy(a) for a in early[i]]
            with torch.no_grad():
                h, *_ = joint(projector(eh), eh[-1],
                              independent_roles=independent_roles)
            h = h.detach().requires_grad_(True)
            carry = ec.detach().requires_grad_(True)
            labels = ["L6_post_NRA"]
            states = [h]
            carries = [carry]
            for k, layer in enumerate(layers[:-1], start=7):
                h, carry = layer(h, carry)
                labels.append(f"L{k}")
                states.append(h)
                carries.append(carry)
            trace = late_trace(layers[-1], h, carry)
            logits, query, _ = model([trace], [prefixes[i]], torch.tensor([slot]))
            z = logits[0]
            nz = torch.from_numpy(native[i][1][slot])
            error = float((z.detach()-nz).abs().max())
            competitor = int(nz.masked_fill(torch.arange(len(nz)) == target,
                                            -torch.inf).argmax())
            margin = z[target]-z[competitor]
            if (error >= .002 or int(z.argmax()) != int(nz.argmax())
                    or abs(float(margin.detach())-float(margins[j])) >= .004):
                raise RuntimeError("native parity failed; no attribution")
            tensors = [*states, *carries, query]
            grads = torch.autograd.grad(margin, tensors, allow_unused=True)
            n = len(states)
            # Unused tensors are not silently interpreted as zero sensitivity.
            by_layer = []
            for k, label in enumerate(labels):
                by_layer.append(dict(boundary=label,
                    hidden=None if grads[k] is None else _metrics(states[k], grads[k]),
                    gt_carry=None if grads[n+k] is None else _metrics(carries[k], grads[n+k])))
            by_layer.append(dict(boundary="L12_readout_query",
                hidden=None if grads[-1] is None else _metrics(query, grads[-1])))
            rows.append(dict(sample_index=int(j), prefix_index=int(i),
                target_id=int(target), competitor_id=competitor,
                native_margin=float(margins[j]), native_max_abs=error,
                layers=by_layer))
    return dict(stage="A10.3-layer-sensitivity", failed_pairs=len(ranked),
                wrong_tokens=len(rows), rows=rows, candidate_accepted=False,
                limitations="Local sensitivities only; causal attribution requires matched interventions.")
