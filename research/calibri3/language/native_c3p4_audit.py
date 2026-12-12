"""Research-only native parity before and after a physical compact-code edit.
No held-out targets, no model promotion, no production C changes."""
import json,struct,subprocess,hashlib
from pathlib import Path
import numpy as np
import torch
from .native_text_bridge import TextRuntime
from .native_late_model import LateModel
from .native_late_weights import records,f32
from .native_full_ffn_model import ScaledMatrix
from .native_tail_layer import TailLayer
from .native_adaptive_codes import export
from .native_c3p4_readout import C3P4Readout
from .native_c3p4_context_tail import prepare_l12_trace,ContextualLate

SOURCES=('native_text_main.c','native_architecture.c','native_core.c','native_bank.c','packed_kernel.c',
 'native_tunnel.c','native_adapters.c','native_legacy.c','native_nra_project.c','native_nra_graph.c',
 'native_nra_structured.c','native_npa.c','native_nra_joint.c','native_nra_onpath.c','native_vocab.c',
 'native_language_head.c','native_copy_head.c','native_tokenizer.c','native_prefix_cache.c','native_upper_cache.c')

def build_audit(out):
    root=Path(__file__).resolve().parent
    main=out/'native_text_audit_main.c';s=(root/SOURCES[0]).read_text()
    pairs=(('int contextual=!strcmp(argv[12],"context");',
            'int audit_context=!strcmp(argv[12],"context_scores");\n    int contextual=audit_context||!strcmp(argv[12],"context");'),
           ('if(feature&&(r->language.count||r->copy.data))return 9;',
            'if(feature&&!audit_context&&(r->language.count||r->copy.data))return 9;\n    if(audit_context&&(!r->language.count||!r->copy.data))return 9;'))
    for a,b in pairs:
        assert s.count(a)==1;s=s.replace(a,b)
    main.write_text(s);exe=out/'native_text_context_audit'
    subprocess.run(['cc','-O3','-march=native','-ffp-contract=off','-fopenmp','-DC3_BATCH','-DC3_PREFIX_CACHE','-DC3_FULL_CACHE','-DC3_CONTEXT=256','-I',str(root),str(main),*[str(root/n) for n in SOURCES[1:]],'-lm','-lpcre2-8','-lz','-o',str(exe)],check=True)
    return exe

def extract(rt,name,prefixes,tokenizer,recipe,head,command,copy=None):
    req=rt.out/(name+'_req.bin');dest=rt.out/(name+'_res.bin')
    with req.open('wb') as f:
        f.write(struct.pack('<I',len(prefixes)))
        for p in prefixes:f.write(struct.pack('<'+'I'*(len(p)+1),len(p),*p))
    stats=rt.call(name,tokenizer,recipe,head,command,req,dest,copy)
    assert stats['core_forwards']==len(prefixes)
    width=352 if command in ('tail7','tail11') else 320
    with dest.open('rb') as f:assert struct.unpack('<I',f.read(4))[0]==len(prefixes)
    n=sum(640+2*53248+len(p)*width for p in prefixes)
    assert dest.stat().st_size==4+4*n
    a=np.fromfile(dest,dtype='<f4',offset=4);off=0;rows=[]
    for p in prefixes:
        t=len(p);h=a[off:off+640].reshape(2,320);off+=640
        z=a[off:off+2*53248].reshape(2,53248);off+=2*53248
        x=a[off:off+t*width];off+=t*width
        extra=(x[:t*320].reshape(t,320),x[t*320:].reshape(t,32)) if width==352 else x.reshape(t,320)
        rows.append((h,z,extra))
    req.unlink();dest.unlink();return rows

def run_audit(plans,recipe,tokenizer,head,copy_path,warm,prefixes,samples,out):
    out=out.resolve()
    torch.set_num_threads(2);torch.manual_seed(20270219)
    # Fixed deterministic coverage of short/long prefixes and both slots.
    order=sorted(range(len(prefixes)),key=lambda i:(len(prefixes[i]),i))
    selected=[order[i*(len(order)-1)//7] for i in range(8)]
    ps=[prefixes[i] for i in selected]
    exe=build_audit(out);rt=TextRuntime(exe,plans,out)
    boundary=extract(rt,'boundary',ps,tokenizer,recipe,'-','tail11')
    raw=plans[0].read_bytes();rec=records(raw);core=plans[1].read_bytes()
    legacy=f32(plans[4].read_bytes());gt=f32(plans[2].read_bytes())
    l11,l12=[TailLayer(raw,rec,core,legacy,gt,l) for l in (10,11)]
    for p in (*l11.parameters(),*l12.parameters(),*warm.parameters()):p.requires_grad_(False)
    traces=[prepare_l12_trace(l11,l12,*[torch.from_numpy(v.copy()) for v in row[2]]) for row in boundary]
    late=LateModel(plans,recipe,[],False)
    late.down=torch.nn.ModuleList([ScaledMatrix(raw,rec[i],True) for i in late.down_ids])
    for m in late.down:m.initial_codes=m.codes.clone()
    model=ContextualLate(late,warm,C3P4Readout(copy_path.read_bytes()))
    slots=torch.tensor([s for p in ps for s in (0,1)])
    ts=[t for t in traces for s in (0,1)];pp=[p for p in ps for s in (0,1)]
    @torch.no_grad()
    def parity(label,rt):
        rows=extract(rt,label,ps,tokenizer,recipe,head,'context_scores',copy_path)
        z,h,c=model(ts,pp,slots)
        nz=torch.from_numpy(np.stack([a[1] for a in rows])).reshape_as(z)
        nh=torch.from_numpy(np.stack([a[0] for a in rows])).reshape_as(h)
        nc=[torch.from_numpy(a[2]) for a in rows for s in (0,1)]
        result={'max_logits_abs':float((z-nz).abs().max()),'max_hidden_abs':float((h-nh).abs().max()),
                'max_context_abs':max(float((a-b).abs().max()) for a,b in zip(c,nc)),
                'top1_equal':bool(torch.equal(z.argmax(-1),nz.argmax(-1)))}
        print('C3P4_NATIVE_PARITY',label,result,flush=True)
        return result,z
    before,z=parity('parent_scores',rt)
    good=lambda a:a['top1_equal'] and max(a[k] for k in ('max_logits_abs','max_hidden_abs','max_context_abs'))<.002
    assert good(before),before
    # Real TRAIN target gradients, not targets from the held-out evaluation.
    ix={i:j for j,i in enumerate(selected)}
    use=[(2*ix[i]+s,k) for i,s,k,w in samples if i in ix]
    assert use
    scores,_,_=model(ts,pp,slots)
    j,y=torch.tensor(use).T
    loss=torch.nn.functional.cross_entropy(scores[j],y);loss.backward()
    grads=[float(m.centers.grad.abs().max()) for m in late.down]
    assert all(np.isfinite(g) and g>0 for g in grads),grads
    # Diagnostic perturbation (not a candidate); exact packed export.
    with torch.no_grad():
        for m in late.down:
            m.codes[0,0]=(m.codes[0,0]+1)%len(m.centers)
    bank=out/'DIAGNOSTIC_BANK.c3pk'
    physical=export(raw,late.down,late.down_ids,bank,True)
    assert sum(x['reassigned_groups'] for x in physical)==6
    after,z2=parity('perturbed_scores',TextRuntime(exe,[bank,*plans[1:]],out))
    report={'stage':'A1.2','prefixes':len(ps),'both_slots':True,'parent_parity':before,
            'perturbed_parity':after,'loss':float(loss.detach()),'gradient_max':grads,
            'physical':physical,'score_change':float((z-z2).abs().max()),
            'same_bank_size':bank.stat().st_size==len(raw),'candidate_accepted':False,
            'research_gate_pass':good(after) and bool((z-z2).abs().max()>0)}
    (out/'C3P4_PARITY_REPORT.json').write_text(json.dumps(report,indent=2))
    print('C3P4_PARITY_REPORT',json.dumps(report),flush=True)
    assert report['research_gate_pass'],report
