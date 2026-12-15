"""TRAIN-only paired context supervision at first divergent answer token.
Same context, different question; both answers share all earlier gold
answer tokens. The loss compares two target logits, not a vocabulary mask.
"""
from collections import defaultdict

def build_pairs(hf,backend,train,prefixes,samples):
    groups=defaultdict(list)
    for r in train:
        if r["task"]=="contrast_context":groups[r["pair"]].append(r)
    idx={tuple(p):i for i,p in enumerate(prefixes)}
    first={i:k for i,s,k,w in samples if s==0}
    def encode(r):
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        g=backend.encode(chat+r["answer"],add_special_tokens=False).ids
        assert g[:len(p)]==p
        return p,g[len(p):]+[2]
    result=[]
    for rows in groups.values():
        assert len(rows)==2 and rows[0]["answer"]!=rows[1]["answer"]
        p,a=encode(rows[0]);q,b=encode(rows[1])
        k=next(i for i,(x,y) in enumerate(zip(a,b)) if x!=y)
        i,j=idx[tuple(p+a[:k])],idx[tuple(q+b[:k])]
        assert a[:k]==b[:k] and first[i]==a[k] and first[j]==b[k]
        result.append((i,j,a[k],b[k]))
    assert len(result)==56 and len({i for a,b,_,_ in result for i in (a,b)})==112
    return result
