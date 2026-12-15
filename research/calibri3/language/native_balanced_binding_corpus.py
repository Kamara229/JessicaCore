"""Counterbalanced Russian relation binding; identical question template in both
fact orders. Original diagonal subject/object holdout remains disjoint."""
from .native_composition_corpus import SUB,OBJ,VERB,dataset
from .native_augmented_composition_corpus import augmentation

def balanced():
    train=[];test=[]
    for s,a in enumerate(SUB):
        for o,c in enumerate(OBJ):
            for v,b in enumerate(VERB):
                ss,oo=(s+1)%4,(o+1)%4
                facts=[f"{a} {b} {c}.",f"{SUB[ss]} {b} {OBJ[oo]}."]
                stem=a.lower() if s<2 else a
                split="BIND_TEST" if s==o else "TRAIN"
                for order in (0,1):
                    ctx=" ".join(facts[::1 if order==0 else -1])
                    q=f"{ctx} Укажи одним словом, какой предмет {b} {stem}."
                    row={"id":f"{split}-balanced-{s}-{o}-{v}-{order}","split":split,
                         "task":"contrast_context","q":q,"answer":c,"cap":24}
                    (test if s==o else train).append(row)
    a,b,c=dataset();d,e=augmentation()
    allrows=a+b+c+d+e+train+test
    assert len(train)==48 and len(test)==16
    assert len({r["q"] for r in allrows})==len(allrows)
    return train,test
