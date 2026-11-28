"""Variable-length causal token scheduling; no padding or target leakage."""
from collections import defaultdict,Counter

def encode(tok,rows,source_ids,features):
    out=[]
    for row in rows:
        p=list(source_ids(tok,row["q"]))
        chat=tok.apply_chat_template([{"role":"user","content":row["q"]}],tokenize=False,add_generation_prompt=True)
        ids=list(tok.encode(chat+row["answer"],add_special_tokens=False))
        eos=int(tok.eos_token_id)
        assert eos==2 and ids[:len(p)]==p and len(ids)>len(p)
        g=ids[len(p):]+[eos]
        assert eos not in g[:-1] and len(p)+len(g)<160
        assert tok.decode(g[:-1],skip_special_tokens=True).strip()==row["answer"]
        out.append({**row,"p":p,"g":g,"features":features(tok,row["q"])})
    return out

def schedule(rows,max_batch=4,parallel_weight=.5):
    """Every gold position once; second slot optional only before EOS.
    Rows carry a positive scalar weight (e.g. protected TRAIN rehearsal).
    Normalize by weighted count of actual supervised positions and slots.
    """
    assert 1<=max_batch<=4 and 0<=parallel_weight<=1 and rows
    assert len({r["id"] for r in rows})==len(rows)
    buckets=defaultdict(list);denom=0.
    for row in rows:
        p,g=row["p"],row["g"]
        w=float(row.get("weight",1.))
        assert w>0 and g[-1]==2 and 2 not in g[:-1] and len(p)+len(g)<160
        for pos,target in enumerate(g):
            next_target=g[pos+1] if pos+1<len(g) else None
            # Bucket on actual prefix length and presence of second target.
            prefix=p+g[:pos]
            secondary=next_target if parallel_weight else None
            buckets[len(prefix),secondary is not None].append(
                {"id":row["id"],"pos":pos,"prefix":prefix,"target":target,
                 "secondary":secondary,"weight":w,"features":row.get("features")})
            denom+=w*(1.+(parallel_weight if secondary is not None else 0.))
    batches=[group[i:i+max_batch] for _,group in sorted(buckets.items()) for i in range(0,len(group),max_batch)]
    assert Counter((r["id"],r["pos"]) for batch in batches for r in batch)==Counter((r["id"],p) for r in rows for p in range(len(r["g"])))
    assert all(len({len(r["prefix"]) for r in b})==1 for b in batches)
    assert all(len({r["secondary"] is not None for r in b})==1 for b in batches)
    return batches,denom

def self_test():
    rows=[{"id":"short","p":[8,9],"g":[10,2],"weight":8},
          {"id":"long","p":[8,9],"g":[11,12,13,2]}]
    batches,d=schedule(rows)
    assert d==25.5
    flat=[r for b in batches for r in b]
    assert len(flat)==6
    assert next(r for r in flat if r["id"]=="long" and r["pos"]==2)["prefix"]==[8,9,11,12]
    assert all(r["secondary"] is None for r in flat if r["target"]==2)
    _,d=schedule(rows,parallel_weight=0.)
    assert d==20.
