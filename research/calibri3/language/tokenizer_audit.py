"""Read-only audit of the original physical tokenizer, no model training."""
import argparse,json,hashlib,time,re,statistics,zlib,unicodedata
from pathlib import Path
from collections import Counter
from transformers import AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
from research.calibri3.language.corpus import corpus

RU=("Сегодня хорошая погода. Мы пойдём гулять в парк.","Пожалуйста, объясни, как работает нейронная сеть.","Модель должна сохранять ранее приобретённые знания.","Врач проверяет состояние пациента и назначает лечение.","Система сжатого воздуха обеспечивает работу оборудования.","Для изготовления изделия требуется соблюдение технологического процесса.","Покупатель заказал новый телефон и оплатил доставку.","Сколько времени необходимо для выполнения задания?")
EN=("The weather is nice today. We will go for a walk in the park.","Please explain how a neural network works.","The model must retain previously acquired knowledge.","The doctor checks the patient’s condition and prescribes treatment.","The compressed air system ensures the equipment operates.","Manufacturing a product requires compliance with the technological process.","The customer ordered a new phone and paid for delivery.","How much time is needed to complete the task?")
SAMPLES=("а","м","мама","Мама","книгу","Мама читает книгу.","Машина стоит возле дома.","The mother reads a book.","Мама читает книгу. Папа моет машину.","Привет! Как дела?","электрооборудование","электроэнцефалография","1234567890","2026-11-29","你好世界","🙂","ё","е\u0308","Ё","й","и\u0306","<|im_end|>","<|endoftext|>","A\x04B","A\x06B","\n","\nМама")

def chat(tok,q):
    return tok.apply_chat_template([{"role":"user","content":q}],tokenize=False,add_generation_prompt=True)
def enc(tok,s):return tok.encode(s,add_special_tokens=False)
def dec(tok,ids,skip=True):return tok.decode(ids,skip_special_tokens=skip,clean_up_tokenization_spaces=False)
def stats(tok,texts):
    ns=[len(enc(tok,t)) for t in texts];w=sum(len(t.split()) for t in texts)
    return {"n":len(texts),"tokens":sum(ns),"words":w,"chars":sum(map(len,texts)),
        "tokens_per_word":sum(ns)/w,"per_text":ns,"roundtrip":sum(dec(tok,enc(tok,t))==t for t in texts)}
def run(f08,out):
    out.mkdir(parents=True,exist_ok=False)
    p=f08/"tokenizer";historical=json.loads((f08/"F08_REPORT.json").read_text())
    for f in historical["tokenizer_files"]:
        raw=(p/f["name"]).read_bytes()
        assert len(raw)==f["bytes"] and hashlib.sha256(raw).hexdigest()==f["sha256"]
    tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
    assert tok.is_fast and len(tok)==tok.vocab_size==49152 and tok.eos_token_id==2
    j=json.loads((p/"tokenizer.json").read_text());v=j["model"]["vocab"]
    assert v==json.loads((p/"vocab.json").read_text())
    assert list(map(tuple,j["model"]["merges"]))==[tuple(x.split(" ")) for x in (p/"merges.txt").read_text().splitlines()[1:]]
    assert tok.get_vocab()==v
    inv={v:k for k,v in bytes_to_unicode().items()};counts=Counter()
    for t,i in v.items():
        if i in tok.all_special_ids:counts["special"]+=1;continue
        try:s=bytes(inv[c] for c in t).decode("utf-8")
        except UnicodeDecodeError:counts["invalid_standalone_utf8"]+=1;continue
        counts["valid_utf8"]+=1
        if any("CYRILLIC" in unicodedata.name(c,"") for c in s):counts["cyrillic"]+=1
        if any("LATIN" in unicodedata.name(c,"") for c in s):counts["latin"]+=1
        if len(s.strip())>=2 and all("CYRILLIC" in unicodedata.name(c,"") for c in s.strip()):counts["pure_cyrillic_2plus"]+=1
    samples=[]
    for s in SAMPLES:
        ids=enc(tok,s)
        samples.append({"text":s,"ids":ids,"n":len(ids),"parts":[dec(tok,[i]) for i in ids],
                        "roundtrip":dec(tok,ids)==s,"literal_roundtrip":dec(tok,ids,False)==s})
    rows=[]
    for split,examples in corpus().items():
        for r in examples:
            pids=enc(tok,chat(tok,r["q"]));full=enc(tok,chat(tok,r["q"])+r["answer"])
            prefix=full[:len(pids)]==pids;g=full[len(pids):]+[tok.eos_token_id]
            rows.append({"id":r["id"],"split":split,"task":r["task"],"prefix":len(pids),
                "target":len(g),"total":len(pids)+len(g),"prefix_ok":prefix,
                "internal_eos":2 in g[:-1],"roundtrip":dec(tok,g[:-1]).strip()==r["answer"],
                "invalid_single_target_tokens":sum("\ufffd" in dec(tok,[i]) for i in g[:-1])})
    groups={}
    for split in ("TRAIN","DEV","ALL"):
        rr=[r for r in rows if split=="ALL" or r["split"]==split]
        groups[split]={"n":len(rr),"prefix_max":max(r["prefix"] for r in rr),
          "target_max":max(r["target"] for r in rr),"total_max":max(r["total"] for r in rr),
          "prefix_ge160":sum(r["prefix"]>=160 for r in rr),
          "total_ge160":sum(r["total"]>=160 for r in rr),
          "internal_eos":sum(r["internal_eos"] for r in rr),
          "bad_prefix":sum(not r["prefix_ok"] for r in rr),
          "bad_roundtrip":sum(not r["roundtrip"] for r in rr),
          "invalid_single_target_tokens":sum(r["invalid_single_target_tokens"] for r in rr)}
    slow=AutoTokenizer.from_pretrained(p,local_files_only=True,use_fast=False)
    comparisons=[{"text":s,"fast":enc(tok,s),"slow":enc(slow,s)} for s in SAMPLES+RU+EN if enc(tok,s)!=enc(slow,s)]
    texts=list(RU+EN)*64
    for _ in range(2):tok(texts,add_special_tokens=False)
    seconds=[]
    for _ in range(5):
        t=time.perf_counter();r=tok(texts,add_special_tokens=False);seconds.append(time.perf_counter()-t)
    sizes={f.name:f.stat().st_size for f in p.iterdir() if f.is_file()}
    report={"tokenizer_files_verified":True,"fast_class":type(tok).__name__,"slow_class":type(slow).__name__,
      "vocab_size":len(tok),"merges":len(j["model"]["merges"]),"model_max_length_config":tok.model_max_length,
      "special_ids":dict(zip(tok.all_special_tokens,tok.all_special_ids)),
      "pad_equals_eos":tok.pad_token_id==tok.eos_token_id,"normalizer":j["normalizer"],
      "pre_tokenizer":j["pre_tokenizer"],"decoder":j["decoder"],"byte_fallback":j["model"]["byte_fallback"],
      "vocab_counts":dict(counts),"base_bytes_present":sum(c in v for c in inv),
      "empty_chat_overhead":len(enc(tok,chat(tok,""))),"chat_template":tok.chat_template,
      "RU":stats(tok,RU),"EN":stats(tok,EN),"pilot":groups,"samples":samples,
      "slow_fast_differences":comparisons,"encode_batch_median_seconds":statistics.median(seconds),
      "encode_batch_texts":len(texts),"file_sizes":sizes,
      "individual_zlib_bytes":sum(len(zlib.compress(f.read_bytes(),9)) for f in p.iterdir() if f.is_file()),
      "training_steps":0,"candidate_accepted":False,"output_gate":0}
    (out/"ROWS.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False))
    (out/"TOKENIZER_AUDIT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print("TOKENIZER_AUDIT",json.dumps(report,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--f08",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.f08,a.out)
