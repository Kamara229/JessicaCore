"""Physical tied-row vocabulary migration preflight, no retained model updates."""
import argparse,json,hashlib
from pathlib import Path
from contextlib import contextmanager
from types import MethodType
import torch
from torch.nn import functional as F
from safetensors.torch import save,load
from tokenizers import Tokenizer
from ..lineage import load_parent
from .baseline import apply_packet,C_SHA
from ..weights.architecture import replace_selected
from ..training.last_head import last_position_head
from research.calibri2.fusion_growth.g30_l6_parallel_preflight import install,digest,G05
from research.calibri2.fusion_growth.g35_full_mps_preflight import native
from research.calibri2.fusion_growth.g41_balanced_joint import balance_scope
from research.calibri2.fusion_growth.f21_native_cpu_integration import prompt_features
from v176.operators import clear

@contextmanager
def appended_embedding(module,rows):
    original=module.forward
    def forward(self,ids):
        assert ids.min()>=0 and ids.max()<49152+len(rows)
        mask=ids>=49152
        old=original(ids.masked_fill(mask,0))
        return torch.where(mask[...,None],F.embedding((ids-49152).clamp(min=0),rows),old)
    module.forward=MethodType(forward,module)
    try:yield
    finally:module.forward=original

def run(g05,f08,parent,c,sweep,out):
    torch.set_num_threads(2);torch.manual_seed(20270208)
    out.mkdir(parents=True,exist_ok=False)
    restored,l6,slot,balance,tok,raw,bpp=load_parent(g05,f08,parent)
    st=restored[0];model,sources=st[:2];child=st[5]
    packet=(c/"v009_candidate.safetensors").read_bytes()
    assert digest(packet)==C_SHA;apply_packet(st,l6,slot,balance,packet)
    source=sources["model.embed_tokens.weight"];emb=model.model.embed_tokens
    assert emb.source is model.lm_head.source is source
    assert tuple(source.shape)==(49152,320)
    rank=child.language_head.up.weight.shape[1]
    assert child.language_head.up.weight.shape[0]==49152
    old_bytes=sum(p.stat().st_size for p in (f08/"tokenizer").rglob("*") if p.is_file())
    archive=sweep/"original_tokenizer.zip";old=tok.backend_tokenizer
    sweep_report=json.loads((sweep/"SWEEP.json").read_text())
    assert [r["added_tokens"] for r in sweep_report]==[512,1024,2048,4096]
    chosen=[sources[f"model.layers.{i}.{k}.weight"] for i in (5,6)
            for k in ("self_attn.v_proj","self_attn.o_proj","mlp.down_proj")]
    q="Повтори слово «мама».";chat=tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
    p=old.encode(chat,add_special_tokens=False).ids
    f=prompt_features(tok,q)
    def run_native(ids,rows=None):
        captures=[]
        handle=model.lm_head.register_forward_pre_hook(lambda m,a:captures.append(a[0][:,-1:,:].detach().clone()))
        try:
            from contextlib import nullcontext
            with install(st,6,l6),balance_scope(st,l6,balance,"balanced"),replace_selected(chosen),last_position_head(model),(appended_embedding(emb,rows) if rows is not None else nullcontext()):
                a,b=native(st,ids,f,slot)
                assert len(captures)==2
                assert st[3].last_forward_coverage==tuple(range(12))
                return [a.detach().clone(),b.detach().clone()],captures
        finally:handle.remove();clear(sources)
    reference,_=run_native(p)
    results=[]
    with torch.no_grad():
        table=source().detach().clone();clear(sources)
    for r in sweep_report:
        n=r["added_tokens"];d=sweep/str(n)
        mapping=json.loads((d/"NEW_ID_MAP.json").read_text())
        assert [x["id"] for x in mapping]==list(range(49152,49152+n))
        assert all(old.decode(x["legacy_ids"])==x["text"] for x in mapping)
        rows=torch.stack([table[x["legacy_ids"]].mean(0) for x in mapping])
        fields={"shared_rows":rows.half().contiguous(),
                "correction_up":torch.zeros(n,rank,dtype=torch.float16),
                "correction_bias":torch.zeros(n,dtype=torch.float16)}
        blob=save(fields);path=out/f"T{n}_INITIAL.safetensors";path.write_bytes(blob)
        restored_fields=load(path.read_bytes())
        assert all(torch.equal(v,restored_fields[k]) for k,v in fields.items())
        rows=restored_fields["shared_rows"].float()
        z,h=run_native(p,rows)
        assert all(torch.equal(a,b) for a,b in zip(reference,z))
        new=Tokenizer.from_file(str(d/"candidate_tokenizer.json"))
        pp=new.encode(chat,add_special_tokens=False).ids
        assert max(pp)>=49152 and new.decode(pp)==old.decode(p)
        zz,hh=run_native(pp,rows)
        ext=[torch.cat((a,F.linear(x[:,0,:],rows)),dim=-1) for a,x in zip(zz,hh)]
        assert all(a.shape==(1,49152+n) and torch.isfinite(a).all() for a in ext)
        # Fixed old denominator (conservative); count complete original archive, delta and actual saved rows.
        delta=(d/"MERGE_DELTA.zlib").stat().st_size
        initial_bpp=bpp+8*(len(packet)-len(raw))/G05
        packed_bpp=initial_bpp+8*(archive.stat().st_size+delta+len(blob)-old_bytes)/G05
        row={"n":n,"tied":True,"rank":rank,"physical_row_packet_bytes":len(blob),
             "merge_delta_bytes":delta,"legacy_logits_exact_on_one_prompt":True,
             "old_prompt_tokens":len(p),"new_prompt_tokens":len(pp),
             "new_id_native_forward":True,"expanded_readout_shape":[1,49152+n],
             "top_ids":[int(a.argmax()) for a in ext],"estimated_packaged_bpp_fixed_denominator":packed_bpp,
             "within_budget_before_runtime_metadata":packed_bpp<=.7}
        results.append(row);print("VOCAB_MIGRATION",json.dumps(row),flush=True)
    final,_=run_native(p)
    assert all(torch.equal(a,b) for a,b in zip(reference,final))
    report={"parent_sha":C_SHA,"rows":results,"original_tied":True,"restored_old_logits":True,
            "training_steps":0,"candidate_accepted":False,
            "limitations":"Physical FP16 initial tied embedding/output rows from old component means; appended rank correction zeros. Existing native path plus supplemental unmasked readout, not a deployed expanded model ABI. One matched legacy prompt and one new segmentation per size; no J7, no quality or speed claim. bpp fixed original denominator includes archive, delta and row packet, excludes additional runtime loader metadata; final integrated package not certified."}
    (out/"MIGRATION_REPORT.json").write_text(json.dumps(report,indent=2))
    print("MIGRATION_REPORT",json.dumps(report),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("g05","f08","parent","c","sweep","out"):p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();run(a.g05,a.f08,a.parent,a.c,a.sweep,a.out)
