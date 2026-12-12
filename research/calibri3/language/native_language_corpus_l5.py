"""Predeclared fresh L5 holdout and tokenizer-level transfer diagnostics.
Only invoke diagnostics after fitting. No holdout answers influence training."""
from .native_language_corpus_l4 import extended,render
FRESH_L5=(
("Девочка","рисует","радугу"),("Папа","открывает","окно"),("Бабушка","вяжет","носки"),("Мальчик","кормит","кролика"),
("Повар","жарит","котлету"),("Учитель","проверяет","диктант"),("Сестра","покупает","перчатки"),("Олег","чинит","пылесос"),
)
def dataset():
    train,old,dev,fresh=extended()
    new=render(FRESH_L5,"FRESH_L5")
    assert len(new)==32
    assert not {r["answer"] for r in new}&{r["answer"] for r in train+dev+fresh}
    return train,old,dev,fresh,new

def audit(hf,backend,rows,training):
    train_ids=set()
    for r in training:
        train_ids.update(backend.encode(r["answer"],add_special_tokens=False).ids)
    report={}
    for r in rows:
        chat=hf.apply_chat_template([{"role":"user","content":r["q"]}],tokenize=False,add_generation_prompt=True)
        p=backend.encode(chat,add_special_tokens=False).ids
        full=backend.encode(chat+r["answer"],add_special_tokens=False).ids
        assert full[:len(p)]==p
        g=full[len(p):]
        key=r["split"]+"/"+r["task"]
        a=report.setdefault(key,{"rows":0,"target_tokens":0,"source_copyable_tokens":0,"unseen_target_tokens":0,"all_target_tokens_in_source_rows":0})
        a["rows"]+=1;a["target_tokens"]+=len(g)
        a["source_copyable_tokens"]+=sum(k in p for k in g)
        a["unseen_target_tokens"]+=sum(k not in train_ids for k in g)
        a["all_target_tokens_in_source_rows"]+=int(all(k in p for k in g))
    return report
