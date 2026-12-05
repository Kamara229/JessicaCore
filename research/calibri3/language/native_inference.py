"""Read-only CPU inference counterpart; preserve original math, hooks, and both slots.
Copied the exact S119Q1/G35 contracts with the training-only gradient condition reversed.
The old native training implementation remains untouched.
"""
from contextlib import contextmanager
import torch
from research.calibri_nra3.s119q1_real43m_onepass_causal_early import EARLY_LAYERS,PLACEHOLDER_MAPPING,build_early_causal_view,check
from research.calibri2.fusion_growth.f06_integrated_recovery import scoped_reduced_native_head_gain
from research.calibri_nra3.s119q2i1_real43m_ru_language_head_joint_training import temporary_learned_native_head
from calibri2.s160 import real_parallel_slots_j7 as s160
from v176.operators import clear

@contextmanager
def inference_early_intervention(model, adapter, *, contextual=True,
                                   view_mapping=PLACEHOLDER_MAPPING):
    """Temporary original decoder hook; one complete forward, never replay.

    Early states and layer5 must be produced by exactly one SAME call.
    Never modify past_key_values, original decoder weights, or later hooks.
    """
    check(len(model.model.layers) == 12
          and adapter.output_gate == 0
          and not adapter.candidate_accepted
          and not adapter.activation_allowed,
          "real original12 plus unpromoted trained child only")
    original_hooks = {
        i:set(layer._forward_hooks)
        for i,layer in enumerate(model.model.layers[:6])
    }
    seen = {}
    witness = {"candidate_forward_calls": 0,
               "early_layer_calls": {},
               "adapter_delta_H320": None,
               "placeholder_mapping": list(view_mapping)}
    handles = []
    completed = False

    def capture(i):
        def hook(_mod, _args, output):
            check(i not in seen, "one real pass through early layer only")
            hidden = output[0] if isinstance(output,tuple) else output
            check(isinstance(hidden,torch.Tensor) and hidden.ndim==3
                  and hidden.shape[-1]==320 and bool(torch.isfinite(hidden).all()),
                  "physical original H320 early layer output")
            seen[i] = hidden.detach()
            witness["early_layer_calls"][i] = 1
            return None
        return hook

    def mid_hook(_mod, _args, output):
        check(5 not in seen and set(seen)==set(range(5)),
              "all previous early layers must execute before layer5")
        hidden = output[0] if isinstance(output,tuple) else output
        check(isinstance(hidden,torch.Tensor) and hidden.ndim==3
              and hidden.shape[0]==1 and hidden.shape[-1]==320
              and bool(torch.isfinite(hidden).all()),
              "real original layer5 returned H320")
        seen[5] = hidden.detach()
        witness["early_layer_calls"][5] = 1
        x = build_early_causal_view(seen,mapping=view_mapping)
        delta = adapter(x,contextual=contextual)
        check(delta.shape == (1,320)
              and not delta.requires_grad and bool(torch.isfinite(delta).all()),
              "inference-only finite onepass child")
        witness["adapter_delta_H320"] = float(
            torch.linalg.vector_norm(delta.detach()).item())
        witness["candidate_forward_calls"] += 1
        patch = torch.cat((torch.zeros_like(hidden[:,:-1,:]),
                           delta.unsqueeze(1)),dim=1)
        injected = hidden + patch
        return (injected,*output[1:]) if isinstance(output,tuple) else injected

    try:
        for idx in range(5):
            handles.append(model.model.layers[idx].register_forward_hook(
                capture(idx)))
        handles.append(model.model.layers[5].register_forward_hook(mid_hook))
        yield witness
        completed = True
        check(witness["candidate_forward_calls"] == 1
              and set(seen) == set(EARLY_LAYERS)
              and len(witness["early_layer_calls"]) == 6,
              "single actual original decoder forward, all early causal states")
    finally:
        for handle in handles:
            handle.remove()
        check(all(set(model.model.layers[i]._forward_hooks) == original_hooks[i]
                  for i in EARLY_LAYERS),
              "temporary causal hooks MUST be removed even on failure")
        if completed:
            check(witness["candidate_forward_calls"] == 1,
                  "single-pass candidate cannot replay early decoder")



@torch.no_grad()
def native_no_grad(st,p,features,slot):
    model,sources,bridge,full,expansion,child,_=st
    device=next(model.parameters()).device
    ids=torch.tensor([p],dtype=torch.long,device=device)
    cap=[]
    handle=model.lm_head.register_forward_pre_hook(lambda _m,args:cap.append(args[0][:,-1:,:]))
    try:
        with torch.no_grad(),scoped_reduced_native_head_gain(child.language_head),temporary_learned_native_head(model,child.language_head) as audit,expansion.prefill_only(model),s160.prefill_only_tunnel(model,full),bridge.prompt_scope("S93",features),inference_early_intervention(model,child,contextual=True) as witness:
            clear(sources)
            try:
                out=model(input_ids=ids,past_key_values=None,use_cache=True,output_hidden_states=False)
                z=out.logits[:,-1,:].float()
                assert out.past_key_values is not None
            finally:clear(sources)
        assert audit["original_head_calls"]==witness["candidate_forward_calls"]==len(cap)==1
        assert full.last_forward_coverage==tuple(range(12))
        with scoped_reduced_native_head_gain(child.language_head):
            s=slot(cap[0]);z2=(model.lm_head(s).float()+child.language_head(s).float())[:,0,:]
        clear(sources)
        assert z.device==z2.device==device and z.shape==z2.shape==(1,49152)
        return z,z2
    finally:handle.remove()

