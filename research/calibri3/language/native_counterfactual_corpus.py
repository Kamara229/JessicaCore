"""Counterfactual curriculum: independently vary object assignment, queried
subject, verb and fact order. Entire diagonal subject/object associations
are excluded from every TRAIN context, not merely from target answers."""
from .native_composition_corpus import SUB,OBJ,VERB,dataset

def contrast(s,other,o,p,v,reverse,which,split):
    facts=[f"{SUB[s]} {VERB[v]} {OBJ[o]}.",f"{SUB[other]} {VERB[v]} {OBJ[p]}."]
    subject=(s,other)[which];obj=(o,p)[which]
    if reverse:facts.reverse()
    name=SUB[subject].lower() if subject<2 else SUB[subject]
    pair=f"{s}-{o}-{p}-{v}-{reverse}"
    return {"id":f"CF-{split}-{pair}-{which}","split":split,"task":"contrast_context",
            "pair":"CF-"+pair,"q":" ".join(facts)+f" Что {VERB[v]} {name}? Ответь одним словом.",
            "answer":OBJ[obj],"cap":24,"associations":[(s,o),(other,p)]}

def counterfactual_dataset():
    base,held,para=dataset()
    by_q={r["q"]:r for r in base}
    augment=[];mixed=[];order=[]
    for s,other in ((0,2),(1,3)):
        for o in range(4):
            for p in range(4):
                if o==p:continue
                n=int(s==o)+int(other==p)
                for v in range(2):
                    for reverse in (0,1):
                        if n==2 and not reverse:continue # existing COMPOSE
                        for which in (0,1):
                            split="TRAIN" if n==0 else "MIXED" if n==1 else "REORDER"
                            r=contrast(s,other,o,p,v,reverse,which,split)
                            if n==0:
                                assert all(a!=b for a,b in r["associations"])
                                if r["q"] in by_q:
                                    assert by_q[r["q"]]["answer"]==r["answer"]
                                else:augment.append(r)
                            elif n==1:mixed.append(r)
                            else:order.append(r)
    assert (len(base),len(augment),len(mixed),len(order))==(52,88,64,8)
    all_rows=base+augment+held+para+mixed+order
    assert len({r["q"] for r in all_rows})==len(all_rows)
    assert len({r["id"] for r in all_rows})==len(all_rows)
    # Each new contrast pair must have both questions, no label leak.
    for part in (augment,mixed,order):
        pairs={}
        for r in part:pairs.setdefault(r["pair"],[]).append(r)
        assert all(len(p)==2 and p[0]["answer"]!=p[1]["answer"] for p in pairs.values())
    return base,augment,held,para,mixed,order
