"""Lossless F08/native BPE representation and exact native tokenizer gate.
No training or change to V009c; all old IDs unchanged.
Test old and upgraded segmentation independently; never equate IDs preserved with skills."""
import argparse,hashlib,json,re,struct,subprocess,time,zlib
from pathlib import Path
from tokenizers import Tokenizer
from transformers import AutoTokenizer
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
from wordfreq import top_n_list
from .corpus import corpus

def export(j,path):
    v=j["model"]["vocab"];merges=j["model"]["merges"]
    assert j["model"]["type"]=="BPE" and j["normalizer"] is None and j["post_processor"] is None
    assert j["pre_tokenizer"]=={"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":True},{"type":"ByteLevel","add_prefix_space":False,"trim_offsets":True,"use_regex":True}]}
    assert j["model"]["dropout"] is None and j["model"]["unk_token"] is None
    assert not j["model"]["byte_fallback"] and not j["model"]["ignore_merges"]
    specials=sorted(j["added_tokens"],key=lambda x:x["id"])
    assert [x["id"] for x in specials]==list(range(17))
    assert all(x["special"] and not any(x[k] for k in ("single_word","lstrip","rstrip","normalized")) and v[x["content"]]==x["id"] for x in specials)
    alphabet=bytes_to_unicode();inverse={s:i for i,s in alphabet.items()}
    atom=[v.get(alphabet[b],65535) for b in range(256)]
    assert sorted(x for x in atom if x!=65535)==list(range(17,252))
    raw=bytearray(struct.pack("<II256H",len(v),len(merges),*atom))
    assert len(v)==len(merges)+252
    for i,(a,b) in enumerate(merges):
        assert 17<=v[a]<i+252 and 17<=v[b]<i+252 and v[a+b]==252+i
        raw.extend(struct.pack("<HH",v[a],v[b]))
    # Independent reconstruction of every original vocabulary string and rank.
    words=[x["content"] for x in specials]+[""]*235
    for b,k in enumerate(atom):
        if k!=65535:words[k]=alphabet[b]
    for i,(a,b) in enumerate(merges):
        ia,ib=struct.unpack_from("<HH",raw,520+4*i)
        assert (words[ia],words[ib])==(a,b)
        words.append(words[ia]+words[ib])
    assert {s:i for i,s in enumerate(words)}==v
    packed=struct.pack("<4sII",b"C3TK",1,len(raw))+zlib.compress(raw,9)
    path.write_bytes(packed)
    assert zlib.decompress(packed[12:])==raw
    raw_words=[s.encode() if i<17 else bytes(inverse[c] for c in s) for i,s in enumerate(words)]
    return raw_words,len(raw)

def run(f08,sweep,vocab,out,n):
    out.mkdir(parents=True,exist_ok=False)
    tok=AutoTokenizer.from_pretrained(f08/"tokenizer",local_files_only=True)
    old=json.loads((f08/"tokenizer"/"tokenizer.json").read_text())
    new=json.loads((sweep/str(n)/"candidate_tokenizer.json").read_text())
    assert all(new["model"]["vocab"][s]==i for s,i in old["model"]["vocab"].items())
    assert new["model"]["merges"][:len(old["model"]["merges"])]==old["model"]["merges"]
    root=Path(__file__).parent;exe=out/"native_tokenizer"
    subprocess.run(["cc","-O3","-ffp-contract=off",str(root/"native_tokenizer.c"),str(root/"native_tokenizer_main.c"),"-lpcre2-8","-lz","-o",str(exe)],check=True)
    held=[w for w in top_n_list("ru",16000) if re.fullmatch("[а-яё]+",w) and int(hashlib.sha256(w.encode()).hexdigest(),16)%5==0]
    assert len(held)==3150
    cases=[(0,w) for w in held]+[(0," "+w) for w in held]+[(0,w.capitalize()) for w in held]
    for rr in corpus().values():
        for r in rr:cases.extend(((0,r["q"]),(0,r["answer"]),(1,r["q"])))
    cases.extend((0,s) for s in [""," ","  ","\t\n","Привет, мир!","Ещё ёжик — это тест.","12345","2026-11-29","12.5 кг","1 234 рубля","001","١٢٣","²³","ⅠⅡⅢ","你好，世界","English isn't hard.","we'll test\n\n  whitespace","🙂","é","é","<|im_start|>user\nПривет<|im_end|>","a<repo_name>b","\u00a0\u2003","а"*100,"\n"*20])
    cases.extend((1,s) for s in ["Привет!","Что такое CALIBRI?","Сколько будет 2 + 3?","Hello, world!"])
    req=out/"REQUESTS.bin"
    with req.open("wb") as f:
        f.write(struct.pack("<I",len(cases)))
        for mode,s in cases:
            b=s.encode();f.write(struct.pack("<II",mode,len(b))+b)
    reports=[]
    for arm,j in (("old",old),("expanded",new)):
        path=out/("TOKENIZER_"+arm+".c3tk")
        words,raw_bytes=export(j,path)
        reference=Tokenizer.from_str(json.dumps(j,ensure_ascii=False))
        dest=out/(arm+"_OUTPUT.bin")
        start=time.perf_counter()
        p=subprocess.run([str(exe.resolve()),str(path.resolve()),str(req.resolve()),str(dest.resolve())],capture_output=True,text=True,check=True)
        seconds=time.perf_counter()-start
        print(p.stdout,flush=True)
        stats=json.loads(p.stdout.split("NATIVE_TOKENIZER ",1)[1])
        data=dest.read_bytes();off=0
        def u32():
            nonlocal off
            x=struct.unpack_from("<I",data,off)[0];off+=4;return x
        assert u32()==len(words)
        for i,w in enumerate(words):
            length=u32();actual=data[off:off+length];off+=length
            assert actual==w,(i,actual,w)
        mismatches=[];matched=0;tokens=0;decoded=0
        for i,(mode,s) in enumerate(cases):
            length=u32();length_bytes=u32()
            ids=list(struct.unpack_from("<"+"I"*length,data,off));off+=4*length
            result=data[off:off+length_bytes];off+=length_bytes
            text=tok.apply_chat_template([{"role":"user","content":s}],tokenize=False,add_generation_prompt=True) if mode else s
            ref=reference.encode(text,add_special_tokens=False).ids
            expected=reference.decode(ref,skip_special_tokens=True)
            same=ids==ref
            good=result.decode("utf8",errors="replace")==expected
            if not same or not good:
                if len(mismatches)<25:mismatches.append({"i":i,"chat":bool(mode),"text":s,"actual":ids,"expected":ref,"decode_equal":good})
            matched+=same;decoded+=good;tokens+=length
        assert off==len(data)
        row={**stats,"arm":arm,"id_parity":matched,"decode_parity":decoded,"tokens":tokens,"all_vocab_raw_bytes_exact":True,
             "compressed_bytes":path.stat().st_size,"raw_table_bytes":raw_bytes,"seconds":seconds,"mismatches":mismatches}
        reports.append(row)
        print("NATIVE_TOKENIZER_REPORT",json.dumps(row,ensure_ascii=False),flush=True)
        dest.unlink()
    vreport=json.loads((vocab/"VOCAB_REPORT.json").read_text())
    assert vreport["extra"]==n and vreport["physical_rows_bit_exact"]
    # Runtime tokenizer data replaces bulky ZIP+delta, never count both.
    # Native tokenizer tester binary is counted conservatively as separate executable.
    # System shared libraries are not bundled, explicitly reported as dependencies.
    total=vreport["package_bytes"]-vreport["tokenizer_archive_and_delta_bytes"]+reports[1]["compressed_bytes"]+exe.stat().st_size
    report={"n":n,"parent_sha":vreport["parent_sha"],"rows":reports,"tokenizer_executable_bytes":exe.stat().st_size,
        "provisional_package_bytes":total,"provisional_package_bpp":8*total/vreport["fixed_denominator"],
        "within_budget":8*total/vreport["fixed_denominator"]<=.7,
        "dependencies":["libpcre2-8","libz","libc"],"training_steps":0,"candidate_accepted":False,
        "limitations":"Native tokenizer process only; raw byte-level decode and original single-user chat formatting. Tokenizer and inference not yet joined in one process, package estimate includes separate tester executable and excludes OS shared libraries. Exact tested parity not universal Unicode guarantee. No J7 or learned vocabulary correction. Previous expanded first-block preservation failed and is not waived."}
    (out/"TOKENIZER_NATIVE_REPORT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print("TOKENIZER_NATIVE_FINAL",json.dumps(report,ensure_ascii=False),flush=True)
    assert report["within_budget"] and all(r["id_parity"]==r["requests"]==r["decode_parity"] for r in reports),report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("f08","sweep","vocab","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--n",type=int,choices=(512,1024,2048,4096),required=True)
    a=p.parse_args();run(a.f08,a.sweep,a.vocab,a.out,a.n)
