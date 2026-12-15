"""Controlled Russian compositional transfer, not unseen vocabulary.

Four subjects, four objects, two verbs. Hold out subject/object pair across
BOTH verbs. Two-fact context is identical for paired questions; changing the
question alone changes the correct answer. Paraphrase heldout templates are
never used for training. Exact output is specified, not open-ended prose.
"""
from collections import Counter
SUB=("Мама","Папа","Анна","Олег")
OBJ=("книгу","сумку","чашку","коробку")
VERB=("берёт","несёт")

def render(s,o,v,split,paraphrase=False):
    a,b,c=SUB[s],VERB[v],OBJ[o]
    ss,oo=(s+2)%4,(o+2)%4
    facts=sorted(((s,f"{a} {b} {c}."),(ss,f"{SUB[ss]} {b} {OBJ[oo]}.")))
    ctx=" ".join(t for _,t in facts)
    sentence=f"{a} {b} {c}."
    stem=a.lower() if s<2 else a
    if paraphrase:
        examples=(
            ("word_copy",f"Запиши только это слово: «{c}».",c),
            ("sentence_construct",f"Запиши полное предложение. Кто: {a}; что делает: {b}; что: {c}. Поставь точку.",sentence),
            ("contrast_context",f"Прочитай: {ctx} Какой предмет {b} {stem}? Напиши только название предмета.",c),
        )
    else:
        examples=(
            ("word_copy",f"Повтори слово «{c}» без кавычек.",c),
            ("sentence_construct",f"Составь предложение в порядке кто — действие — объект. Объект: {c}. Действие: {b}. Кто: {a}. Начни с заглавной буквы, поставь точку.",sentence),
            ("contrast_context",f"{ctx} Что {b} {stem}? Ответь одним словом.",c),
        )
    # word copy prompts duplicate across facts; include only one per object
    # in TRAIN. Holdout copy would be memorization, so exclude it there.
    rows=[]
    for task,q,answer in examples:
        if task=="word_copy":continue
        key=f"{split}-{s}-{o}-{v}-{task}"
        rows.append({"id":key,"split":split,"task":task,"q":q,"answer":answer,"cap":24,
                     "pair":f"{v}-{min(s,ss)}-{o if s<ss else oo}"})
    return rows

def dataset():
    train=[];hold=[];para=[]
    for s in range(4):
        for o in range(4):
            for v in range(2):
                if s==o:
                    hold+=render(s,o,v,"COMPOSE")
                    para+=render(s,o,v,"PARAPHRASE",True)
                else:train+=render(s,o,v,"TRAIN")
    # Add each lexical item once, with explicit copying tasks.
    for i,o in enumerate(OBJ):
        train.append({"id":f"TRAIN-copy-{i}","split":"TRAIN","task":"word_copy",
                      "q":f"Повтори слово «{o}» без кавычек.","answer":o,"cap":24})
    assert (len(train),len(hold),len(para))==(52,16,16)
    rows=train+hold+para
    assert len({r["q"] for r in rows})==len(rows)
    assert not {r["answer"] for r in train if r["task"]=="sentence_construct"}&{r["answer"] for r in hold if r["task"]=="sentence_construct"}
    for part in (train,hold,para):
        pairs={}
        for r in part:
            if r["task"]=="contrast_context":pairs.setdefault(r["pair"],[]).append(r)
        assert all(len(x)==2 and x[0]["answer"]!=x[1]["answer"] for x in pairs.values())
    return train,hold,para

def pair_metrics(generated,rows):
    lookup={r["id"]:r for r in rows};groups={}
    for r in generated:
        if r["task"]!="contrast_context":continue
        src=lookup[r["id"]]
        groups.setdefault((r["split"],src["pair"]),[]).append(r)
    result={}
    for (split,key),p in groups.items():
        assert len(p)==2
        a=result.setdefault(split,{"pairs":0,"both_exact_EOS":0,"different_outputs":0})
        a["pairs"]+=1
        a["both_exact_EOS"]+=int(all(x["exact_EOS"] for x in p))
        a["different_outputs"]+=int(p[0]["answer"]!=p[1]["answer"])
    return result

def coverage(hf,backend,train,held):
    def target(r):
        q=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(q,add_special_tokens=False).ids
        g=backend.encode(q+r["answer"],add_special_tokens=False).ids
        assert g[:len(p)]==p
        return p,g[len(p):]
    known={k for r in train for k in target(r)[1]}
    report={}
    for r in held:
        p,g=target(r)
        x=report.setdefault(r["split"],{"rows":0,"target_tokens":0,"unseen_target_tokens":0,"source_copyable_tokens":0})
        x["rows"]+=1;x["target_tokens"]+=len(g)
        x["unseen_target_tokens"]+=sum(k not in known for k in g)
        x["source_copyable_tokens"]+=sum(k in p for k in g)
    return report
