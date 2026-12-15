"""CALIBRI 3.0: ID-preserving Russian BPE extension, tokenizer-only candidate."""
import argparse,copy,hashlib,json,re,zipfile,zlib
from functools import lru_cache
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
from wordfreq import top_n_list
from .corpus import corpus

def run(f08,out,budgets=(512,)):
    out.mkdir(parents=True,exist_ok=False)
    src=f08/"tokenizer"
    original=AutoTokenizer.from_pretrained(src,local_files_only=True)
    j=json.loads((src/"tokenizer.json").read_text())
    v=j["model"]["vocab"];initial=dict(v);merges=j["model"]["merges"]
    assert len(v)==49152 and original.eos_token_id==2
    hist=json.loads((f08/"F08_REPORT.json").read_text())
    files={p.name:p.read_bytes() for p in src.iterdir() if p.is_file()}
    for item in hist["tokenizer_files"]:
        assert hashlib.sha256(files[item["name"]]).hexdigest()==item["sha256"]
    archive=out/"original_tokenizer.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k,b in sorted(files.items()):z.writestr(k,b)
    with zipfile.ZipFile(archive) as z:
        assert {k:z.read(k) for k in z.namelist()}==files
        restored=out/"restored";restored.mkdir();z.extractall(restored)
    recovered=AutoTokenizer.from_pretrained(restored,local_files_only=True)
    assert recovered.get_vocab()==original.get_vocab()
    old=original.backend_tokenizer
    words=[w for w in top_n_list("ru",16000) if re.fullmatch("[а-яё]+",w)]
    train=[w for w in words if int(hashlib.sha256(w.encode()).hexdigest(),16)%5]
    held=[w for w in words if not int(hashlib.sha256(w.encode()).hexdigest(),16)%5]
    seq=Counter()
    for i,w in enumerate(train):
        for text in (w," "+w,w.capitalize()):
            seq[tuple(old.encode(text,add_special_tokens=False).tokens)]+=1+int(8/(1+i/500))
    inv={v:k for k,v in bytes_to_unicode().items()}
    @lru_cache(maxsize=262144)
    def valid(s):
        try:t=bytes(inv[c] for c in s).decode("utf8")
        except (KeyError,UnicodeDecodeError):return False
        return bool(re.fullmatch(" ?[А-Яа-яЁё]+",t))
    def add(pair):
        a,b=pair;s=a+b
        assert a in v and b in v and s not in v
        v[s]=len(v);merges.append([a,b])
        updated=Counter()
        for row,n in seq.items():
            i=0;new=[]
            while i<len(row):
                if i+1<len(row) and row[i:i+2]==pair:new.append(s);i+=2
                else:new.append(row[i]);i+=1
            updated[tuple(new)]+=n
        seq.clear();seq.update(updated)
    # Ensure individual Russian letters get their own token first.
    for c in "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ":
        p=tuple(old.encode(c,add_special_tokens=False).tokens)
        if len(p)==2 and "".join(p) not in v:add(p)
    assert budgets==tuple(sorted(set(budgets))) and all(0<b<=4096 for b in budgets)
    reports=[]
    for budget in budgets:
        while len(v)<49152+budget:
            pairs=Counter()
            for row,n in seq.items():
                for a,b in zip(row,row[1:]):
                    if a+b not in v and valid(a+b):pairs[a,b]+=n
            if not pairs:break
            pair=min(pairs,key=lambda k:(-pairs[k],k));add(pair)
        assert len(v)==49152+budget and all(v[k]==i for k,i in initial.items())
        new=Tokenizer.from_str(json.dumps(j,ensure_ascii=False))
        assert all(new.token_to_id(k)==i for k,i in initial.items())
        assert all(new.token_to_id(t["content"])==t["id"] for t in j["added_tokens"])
        def measure(texts):
            a=b=0;bad=[];changed=0
            for s in texts:
                x=old.encode(s,add_special_tokens=False).ids;y=new.encode(s,add_special_tokens=False).ids
                assert recovered.encode(s,add_special_tokens=False)==x
                a+=len(x);b+=len(y);changed+=x!=y
                if old.decode(x)!=new.decode(y) or new.decode(y)!=s:bad.append(s)
            return {"n":len(texts),"old_tokens":a,"new_tokens":b,"reduction":1-b/a,"changed":changed,"bad_roundtrip":bad[:20],"bad_count":len(bad)}
        splits=corpus()
        results={"heldout_words":measure(held),"TRAIN_prompts":measure([r["q"] for r in splits["TRAIN"]]),
            "DEV_prompts":measure([r["q"] for r in splits["DEV"]]),"DEV_answers":measure([r["answer"] for r in splits["DEV"]]),
            "English":measure(["The mother reads a book.","Please explain how a neural network works.","A doctor checks the patient.","We will go to the park."])}
        mapping=[]
        for s,i in sorted(v.items(),key=lambda kv:kv[1]):
            if i>=49152:
                text=bytes(inv[c] for c in s).decode("utf8")
                ids=old.encode(text,add_special_tokens=False).ids
                assert old.decode(ids)==text
                mapping.append({"id":i,"text":text,"legacy_ids":ids})
        assert len(mapping)==budget
        dest=out if len(budgets)==1 else out/str(budget)
        dest.mkdir(exist_ok=True)
        new.save(str(dest/"candidate_tokenizer.json"))
        (dest/"NEW_ID_MAP.json").write_text(json.dumps(mapping,ensure_ascii=False,indent=2))
        # Store only appended merges as a reproducible compressed delta.
        delta=json.dumps(merges[-budget:],ensure_ascii=False,separators=(",",":")).encode("utf8")
        packed=zlib.compress(delta,9)
        (dest/"MERGE_DELTA.zlib").write_bytes(packed)
        restored_j=json.loads((src/"tokenizer.json").read_text())
        for a,b in json.loads(zlib.decompress(packed)):
            assert a in restored_j["model"]["vocab"] and b in restored_j["model"]["vocab"]
            assert a+b not in restored_j["model"]["vocab"]
            restored_j["model"]["vocab"][a+b]=len(restored_j["model"]["vocab"])
            restored_j["model"]["merges"].append([a,b])
        assert restored_j==j
        assert all(r["bad_count"]==0 for r in results.values())
        letters="абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
        letter_single=sum(len(new.encode(c,add_special_tokens=False).ids)==1 for c in letters)
        report={"added_tokens":budget,"merge_delta_bytes":len(packed),"delta_exact_restore":True,"single_token_russian_letters":letter_single,"old_vocab":49152,"candidate_vocab":len(v),"old_ids_preserved":True,
            "train_words":len(train),"heldout_words":len(held),"results":results,
            "original_bytes":sum(map(len,files.values())),"zip_bytes":archive.stat().st_size,
            "zip_exact_restore":True,"model_weights_changed":False,"candidate_accepted":False,
            "limitations":"Candidate tokenizer only: existing model cannot consume IDs >=49152. Old IDs preserved does not imply unchanged segmentation. Held-out words disjoint from extension training list, not old model pretraining. No runtime speed, quality, J7 or final bpp claim."}
        (dest/"TOKENIZER_UPGRADE_REPORT.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
        reports.append(report)
        print("TOKENIZER_UPGRADE",json.dumps(report,ensure_ascii=False),flush=True)

    (out/"SWEEP.json").write_text(json.dumps(reports,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--f08",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--budgets",type=int,nargs="+",default=[512])
    a=p.parse_args();run(a.f08,a.out,tuple(a.budgets))
