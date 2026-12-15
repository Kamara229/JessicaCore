"""Augment only off-diagonal facts. Keep all diagonal compositions excluded."""
from .native_composition_corpus import SUB,OBJ,VERB,dataset

def augmentation():
    aug=[];fresh=[]
    for s,a in enumerate(SUB):
        for o,c in enumerate(OBJ):
            for v,b in enumerate(VERB):
                ss,oo=(s+2)%4,(o+2)%4
                # Reverse the original fact order; both questions share the same context.
                facts=sorted(((s,f"{a} {b} {c}."),(ss,f"{SUB[ss]} {b} {OBJ[oo]}.")),reverse=True)
                ctx=" ".join(t for _,t in facts)
                stem=a.lower() if s<2 else a
                split="FRESH" if s==o else "TRAIN"
                target=fresh if s==o else aug
                for task,q,answer in (
                    ("sentence_construct",f"Действие: {b}. Кто: {a}. Предмет: {c}. Напиши одно предложение с точкой.",f"{a} {b} {c}."),
                    ("contrast_context",f"{ctx} Назови предмет: что {b} {stem}? Только одно слово.",c)):
                    target.append({"id":f"{split}-alt-{s}-{o}-{v}-{task}","split":split,"task":task,"q":q,"answer":answer,"cap":24})
    train,held,para=dataset()
    assert len(aug)==48 and len(fresh)==16
    allrows=train+held+para+aug+fresh
    assert len({r["q"] for r in allrows})==len(allrows)
    assert not {r["answer"] for r in train+aug if r["task"]=="sentence_construct"} & {r["answer"] for r in held+para+fresh if r["task"]=="sentence_construct"}
    return aug,fresh
