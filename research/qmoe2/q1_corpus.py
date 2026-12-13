"""Q1 deterministic bilingual pilot. Generated examples are original, not external teacher outputs.
Disjoint wording families and numeric ranges; audit file never used for optimization.
Open tasks are constrained synthetic text, not a substitute for human-rated open generation.
"""
import json, random, re, hashlib, unicodedata
from pathlib import Path
from collections import Counter
SEED=20261213
def norm(s):return " ".join(unicodedata.normalize("NFKC",s).casefold().split())
def row(split,lang,kind,i,p,a,need=None,rule="exact"):
    return {"id":f"{split}_{lang}_{kind}_{i:04d}","lang":lang,"kind":kind,"prompt":p,"answer":a,"need":need or [a],"rule":rule}
def make(split,n):
    k={"train":0,"dev":1,"audit":2}[split];r=random.Random(SEED+10*k)
    out=[];used=set()
    names_en=["Mira","Tessa","Nora","Lena","Iris","Rosa","Dana","Vera","Clara","Maya"]
    names_ru=["Мира","Тая","Нора","Лена","Ира","Роза","Дана","Вера","Клара","Майя"]
    en_colors=["red","blue","green","white","black","yellow","purple","orange"]
    ru_colors=["красный","синий","зелёный","белый","чёрный","жёлтый","фиолетовый","оранжевый"]
    en_obj=["box","bag","cup","book","pencil","ball","scarf","coat"]
    ru_obj=["ящик","пакет","стакан","блокнот","карандаш","мяч","шарф","плащ"]
    # Each category has split-specific prompt frames. All data are synthetic, verifiable.
    for lang in ["en","ru"]:
        for i in range(n//2):
            kind=["math","context","format","logic","writing","dialogue"][i%6]
            a=r.randint(11+30*k,39+30*k);b=r.randint(2+8*k,10+8*k)
            c=r.randrange(8);d=r.randrange(8);j=r.randrange(10);j2=(j+r.randint(1,9))%10
            name=(names_en if lang=="en" else names_ru)[j];other=(names_en if lang=="en" else names_ru)[j2]
            color=(en_colors if lang=="en" else ru_colors)[c];obj=(en_obj if lang=="en" else ru_obj)[d]
            tag=f"{a}{b}{i:04d}"
            if kind=="math":
                op=i//6%3
                ans=str(a+b if op==0 else a-b if op==1 else a*b);sign=["+","-","×"][op]
                p=([f"Calculate {a} {sign} {b}. Reply with only the result.",f"Give the integer value of {a} {sign} {b}, nothing else.",f"Evaluate this expression: {a} {sign} {b}. Output one number."] if lang=="en" else [f"Вычисли {a} {sign} {b}. Напиши только результат.",f"Укажи целое значение выражения {a} {sign} {b} без пояснений.",f"Реши пример {a} {sign} {b}. В ответе одно число."])[k]
                x=row(split,lang,kind,i,p,ans,rule="number")
            elif kind=="context":
                ans=str(a)
                p=([f"{name} has {a} tickets. {other} has {b} tickets. How many tickets does {name} have? Just the number.",f"In the inventory, {name} owns {a} items and {other} owns {b}. Report the count for {name} only.",f"Read the record: {name}: {a} stamps; {other}: {b} stamps. State the number of stamps belonging to {name}."] if lang=="en" else [f"У {name} есть {a} билетов, у {other} — {b}. Сколько билетов у {name}? Только число.",f"В записи указано: {name} — {a} предметов, {other} — {b}. Назови количество предметов у {name}.",f"Прочитай: {name} — {a} марок, {other} — {b} марок. Укажи число марок у {name}."])[k]
                x=row(split,lang,kind,i,p,ans,rule="number")
            elif kind=="format":
                ans=f"{a}, {b}"
                p=([f"Return these two numbers in order, separated by a comma: {a} and {b}.",f"Write a comma-separated pair with first {a} and second {b}; no prose.",f"Format the values {a} then {b} as a two-element comma-separated list."] if lang=="en" else [f"Запиши через запятую по порядку два числа: {a} и {b}.",f"Выведи пару чисел: первым {a}, вторым {b}, раздели запятой.",f"Оформи значения {a} и затем {b} как список из двух чисел через запятую."])[k]
                x=row(split,lang,kind,i,p,ans,rule="pair")
            elif kind=="logic":
                ans=name if i//6%2==0 else other;v,w=(a,b) if ans==name else (b,a)
                p=([f"{name} has {v} coins; {other} has {w}. Who has more? Answer with the name.",f"Compare the scores of {name} ({v}) and {other} ({w}). Name the higher scorer.",f"Two jars hold {v} and {w} beads, belonging to {name} and {other} respectively. Who owns more beads?"] if lang=="en" else [f"У {name} {v} монет, у {other} {w}. У кого больше? Назови имя.",f"Сравни баллы: {name} — {v}, {other} — {w}. Кто набрал больше?",f"В двух банках {v} и {w} бусин. Их владельцы соответственно {name} и {other}. У кого больше бусин?"])[k]
                x=row(split,lang,kind,i,p,ans)
            elif kind=="writing":
                if lang=="en":
                    ans=f"{name} found a {color} {obj}. It was marked {tag}."
                    p=[f"Write two short sentences about {name} finding a {color} {obj} marked {tag}.",f"Make a two-sentence scene: {name}, a {color} {obj}, label {tag}.",f"Tell a tiny story in two sentences including {name}, a {color} {obj}, and the label {tag}."][k]
                else:
                    ans=f"{name} нашла {color} {obj}. На нём был номер {tag}."
                    p=[f"Напиши два коротких предложения: {name} нашла {color} {obj} с номером {tag}.",f"Составь сцену из двух предложений: {name}, {color} {obj}, номер {tag}.",f"Расскажи маленькую историю в двух предложениях, используй имя {name}, предмет «{color} {obj}» и номер {tag}."][k]
                x=row(split,lang,kind,i,p,ans,[name,color,obj,tag],"slots")
            else:
                if lang=="en":
                    ans=f"Thank you, {name}. I will arrive at {b}:00."
                    p=[f"{name} invites you at {b}:00. Thank them and confirm the time in a short reply.",f"Reply politely to {name}, accepting the invitation for {b}:00.",f"Write a brief message to {name}: express thanks and confirm arrival at {b}:00."][k]
                    need=[name,"thank",f"{b}:00"]
                else:
                    ans=f"Спасибо, {name}. Я приду в {b}:00."
                    p=[f"{name} приглашает тебя в {b}:00. Поблагодари и подтверди время.",f"Вежливо ответь {name}, что принимаешь приглашение на {b}:00.",f"Напиши короткое сообщение для {name}: вырази благодарность и подтверди прибытие в {b}:00."][k]
                    need=[name,"спасибо",f"{b}:00"]
                # Deduplicate repeated invitations by a unique appointment detail.
                p+=f" Reference {tag}." if lang=="en" else f" Код записи {tag}."
                x=row(split,lang,kind,i,p,ans,need,"slots")
            if norm(x["prompt"]) in used:continue
            used.add(norm(x["prompt"]));out.append(x)
    return out
def score(x,text):
    t=norm(text);ans=norm(x["answer"])
    if x["rule"]=="number":
        return bool(re.fullmatch(r"[+-]?\d+[.!]?",t)) and t.rstrip(".!")==ans
    if x["rule"]=="pair":return bool(re.fullmatch(r"\d+\s*,\s*\d+[.!]?",t)) and re.findall(r"\d+",t)==re.findall(r"\d+",ans)
    if x["rule"]=="exact":return t.rstrip(".!")==ans
    return all(norm(s) in t for s in x["need"]) and len(t)>5 and norm(x["prompt"]) not in t
def write(root):
    root.mkdir(exist_ok=True,parents=True);allp=set();stats={}
    for s,n in [("train",5000),("dev",500),("audit",1000)]:
        # Oversampling gives exact requested size after dedup, balanced by language.
        raw=make(s,n*2)
        rows=[x for lang in ("en","ru") for x in [a for a in raw if a["lang"]==lang][:n//2]]
        assert len(rows)==n and len({norm(x["prompt"]) for x in rows})==n
        assert not allp.intersection(norm(x["prompt"]) for x in rows);allp.update(norm(x["prompt"]) for x in rows)
        p=root/(s+".json");p.write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        stats[s]={"count":n,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"kinds":dict(Counter(x["kind"] for x in rows))}
    (root/"manifest.json").write_text(json.dumps({"seed":SEED,"provenance":"original synthetic templates; disjoint split wording/numeric ranges; no external teacher; no human free-text assessment", "splits":stats},indent=2))
    print("CORPUS",json.dumps(stats),flush=True)
if __name__=="__main__":
    import sys
    write(Path(sys.argv[1]))
