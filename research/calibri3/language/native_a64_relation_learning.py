"""A6.4: native TRAIN-only order-pair evaluation and NRA role sensitivity.
No held-out labels enter screening. Operates on whichever checkpoint has
already been accepted, not a hard-coded older version."""
import numpy as np
from .native_a64_relation_plan import layout,edit,proposals,pair_rank,rank_key
from .native_a62h_first_token import focus_samples
from .native_route_learning import train_values,sha
from .native_text_bridge import TextRuntime
from .native_experiment_parallel import ordered

def binding_pairs(prefixes,samples,evaluation,hf,backend):
    lookup={tuple(p):i for i,p in enumerate(prefixes)}
    by_prefix={}
    for j,(i,s,y,w) in enumerate(samples):
        if s==0:by_prefix.setdefault(i,[]).append(j)
    groups={}
    for row in evaluation:
        if row['split']!='BIND_TRAIN':continue
        stem,order=row['id'].rsplit('-',1);order=int(order)
        assert order in (0,1)
        chat=hf.apply_chat_template([{'role':'user','content':row['q']}],tokenize=False,add_generation_prompt=True)
        i=lookup[tuple(backend.encode(chat,add_special_tokens=False).ids)]
        js=by_prefix[i];assert len(js)==1
        g=groups.setdefault(stem,{})
        assert order not in g
        g[order]=(js[0],row['answer'])
    result=[]
    for stem,g in sorted(groups.items()):
        assert set(g)=={0,1} and g[0][1]==g[1][1]
        a,b=g[0][0],g[1][0]
        assert samples[a][2]==samples[b][2]
        result.append((a,b))
    assert len(result)==24
    assert sorted(j for pair in result for j in pair)==sorted(focus_samples(prefixes,samples,evaluation,hf,backend))
    return np.asarray(result,dtype=int)

def train_relations(plans,recipe,tokenizer,head,copy,prefixes,samples,pairs,
                    fast,out,workers,base_ce,base_m,reserve):
    """Bounded 8-role sensitivity audit, 16 proposals, up to 4 full guards.
    Inputs are exact native scores/floors of the current accepted parent.
    Returns physical graph and report; caller must run native generation."""
    raw=plans[5].read_bytes();size,offsets=layout(out);assert len(raw)==size
    weights=np.asarray([s[3] for s in samples]);anchor=base_m>0
    assert len(base_ce)==len(base_m)==len(reserve)==len(samples)
    assert np.all(reserve[anchor]<=base_m[anchor])
    focus=set(pairs.ravel().tolist())
    rng=np.random.default_rng(20270228)
    replay=sorted({i for i,s,y,w in samples if w>=4})
    near=sorted(np.where(anchor)[0],key=lambda j:float(base_m[j]-reserve[j]))[:16]
    chosen=sorted({samples[j][0] for j in focus|set(near)}|set(map(int,rng.choice(replay,min(12,len(replay)),replace=False))))
    ix={i:j for j,i in enumerate(chosen)}
    mask=np.array([i in ix for i,s,y,w in samples])
    inds=np.where(mask)[0];remap={int(j):i for i,j in enumerate(inds)}
    local=np.asarray([[remap[int(j)] for j in pair] for pair in pairs])
    ss=[(ix[i],s,y,w) for i,s,y,w in samples if i in ix];ps=[prefixes[i] for i in chosen]
    sw=weights[mask];screen_before=pair_rank(base_ce[mask],base_m[mask],local,sw)
    before=pair_rank(base_ce,base_m,pairs,weights)
    def evaluate(item,full):
        label,field,changes,candidate=item
        name='a64_'+('full_' if full else 'screen_')+label
        path=out/(name+'.bin');path.write_bytes(candidate)
        try:
            rt=TextRuntime(fast,[*plans[:5],path,*plans[6:]],out)
            return train_values(rt,name,prefixes if full else ps,samples if full else ss,tokenizer,recipe,head,copy)
        finally:path.unlink(missing_ok=True)
    # Probe every role with a single bounded trust perturbation. Measure
    # actual token effects rather than assuming a role ID denotes an agent.
    probes=[(f'probe_{r}','trust',[(r,.03125)],edit(raw,offsets,'trust',[(r,.03125)])) for r in range(8)]
    sensitivity=[]
    for r,(c,m) in enumerate(ordered(lambda x:evaluate(x,False),probes,workers)):
        q=pair_rank(c,m,local,sw)
        sensitivity.append({'role':r,'metrics':q,'focus_margin_effect':float(np.abs(m[local]-base_m[mask][local]).mean())})
    roles=[x['role'] for x in sorted(sensitivity,key=lambda x:(-x['focus_margin_effect'],x['role']))[:2]]
    jobs=proposals(raw,offsets,roles);rows=[];eligible=[]
    for item,(c,m) in zip(jobs,ordered(lambda x:evaluate(x,False),jobs,workers)):
        label,field,changes,_=item;q=pair_rank(c,m,local,sw)
        lost=int((anchor[mask]&(m<=0)).sum());fail=int((anchor[mask]&(m<reserve[mask])).sum())
        rows.append({'label':label,'field':field,'changes':changes,'metrics':q,'lost':lost,'reserve_fail':fail})
        if not lost and not fail and q['global_ce']<screen_before['global_ce']-1e-7 and rank_key(q)<rank_key(screen_before):
            eligible.append((rank_key(q),label,item))
    best=before;best_raw=raw;selected=None;final_m=base_m;final_ce=base_ce
    shortlist=sorted(eligible,key=lambda v:v[:2])[:4]
    for v,(c,m) in zip(shortlist,ordered(lambda x:evaluate(x[2],True),shortlist,workers)):
        q=pair_rank(c,m,pairs,weights);lost=int((anchor&(m<=0)).sum());fail=int((anchor&(m<reserve)).sum())
        next(x for x in rows if x['label']==v[1]).update(full=q,full_lost=lost,full_reserve_fail=fail)
        if not lost and not fail and q['global_ce']<before['global_ce']-1e-7 and rank_key(q)<rank_key(best):
            best=q;best_raw=v[2][3];selected=v[1];final_m=m;final_ce=c
    graph=out/'A64_NRA_GRAPH.bin';graph.write_bytes(best_raw)
    assert len(best_raw)==len(raw)
    fit={'before':before,'after':best,'selected':selected,'sensitivity':sensitivity,
         'selected_roles':roles,'proposals':rows,'screen_prefixes':len(ps),
         'full_samples':len(samples),'full_candidates':len(shortlist),
         'changed_coefficients':int(np.count_nonzero(np.frombuffer(raw,dtype='<f4')!=np.frombuffer(best_raw,dtype='<f4'))),
         'parent_graph_sha':sha(plans[5]),'graph_sha':sha(graph)}
    return graph,fit,final_ce,final_m
