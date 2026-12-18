# Embedded into remote probe by prepare script.
import numpy as np, struct, zstandard as zstd
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize
from pathlib import Path
phase="k25_reference"
ids_path=root/"k25-ids.bin"
full_deadline=experiment_deadline
def timed_suite(label,selected,minutes,**kwargs):
    global experiment_deadline
    experiment_deadline=min(full_deadline-90,time.monotonic()+minutes*60)
    try:return generate_suite(label,selected,context=1024,budget=40,answer_budget=32,**kwargs)
    finally:experiment_deadline=full_deadline
base=timed_suite("k25_reference",tasks,31,extra_env={"K22_PLE_IDS":str(ids_path)})
primary=base["tests"]
assert ids_path.is_file() and base.get("server_ready") and primary
ids=np.unique(np.fromfile(ids_path,dtype="<u4"))
shard=next(modeldir/e["path"] for e in manifest if "-00003-of-" in e["path"])
reader=GGUFReader(str(shard))
tensor=next(t for t in reader.tensors if t.name=="per_layer_token_embd.weight")
assert int(tensor.n_bytes)==28800138240 and int(tensor.tensor_type)==int(GGMLQuantizationType.IQ4_NL)
assert int(tensor.shape[0])==160
nr=int(tensor.shape[1]); offset=int(tensor.data_offset); rb=90
assert nr*rb==int(tensor.n_bytes) and np.all(ids<nr)
rng=np.random.default_rng(25000+K25_BATCH)
starts=rng.integers(0,nr-8192,size=5)
train_ids=np.arange(starts[0],starts[0]+8192,dtype=np.uint32)
hold=np.unique(np.concatenate([np.arange(s,s+8192,dtype=np.uint32) for s in starts[1:]]))
hold=np.setdiff1d(hold,np.union1d(train_ids,ids))
train_ids=np.setdiff1d(train_ids,ids)
def read_rows(selected):
    x=np.empty((len(selected),rb),np.uint8)
    with shard.open("rb") as f:
        for i,j in enumerate(selected):
            f.seek(offset+int(j)*rb);raw=f.read(rb);assert len(raw)==rb
            x[i]=np.frombuffer(raw,np.uint8)
    return dequantize(x,GGMLQuantizationType.IQ4_NL).reshape(-1,160).astype(np.float32)
phase="k25_unique_rows"
xtr=read_rows(train_ids);xt=read_rows(hold);xa=read_rows(ids)
records=[];paths={}
for g,bits in ((40,8),(160,7)):
    book=train_book(xtr,g,bits)
    sample=root/f"k25-hold-{bits}.bin"; rec=make_archive(sample,hold,xt,book,g,bits)
    rec.update(label="disjoint_contiguous_holdout",training_rows=len(train_ids),source_tensor_rows=nr)
    checkpoint("k25_physical_sample",rec); records.append(rec)
    targeted=root/f"k25-live-{bits}.bin"; live=make_archive(targeted,ids,xa,book,g,bits)
    live.update(label="baseline_requested_unique_rows",source_tensor_rows=nr,original_rows_retained=True)
    checkpoint("k25_live_archive",live);paths[bits]=str(targeted)
del xtr,xt,xa,tensor,reader
phase="k25_generation"
# Complete only the reference tests that actually ran. Same prompts, same decoding.
tested={x["id"] for x in primary if x.get("final_answer_complete")}
selected=[t for t in tasks if t[1] in tested]
assert selected
def summarize(alt):
    import re
    aa={x["id"]:x for x in primary};bb={x["id"]:x for x in alt["tests"]}
    common_ids=sorted(aa.keys()&bb.keys())
    complete=[i for i in common_ids if aa[i].get("final_answer_complete") and bb[i].get("final_answer_complete")]
    marks=alt.get("k25_markers",[])
    counts=[tuple(map(int,m.groups())) for line in marks if (m:=re.search(r"hits=(\d+) misses=(\d+)",line))]
    hits=max((x[0] for x in counts),default=0); misses=max((x[1] for x in counts),default=0)
    rec=dict(label=alt["label"],paired=len(complete),reference_correct=sum(bool(aa[i].get("correct")) for i in complete),archive_correct=sum(bool(bb[i].get("correct")) for i in complete),hits=hits,misses=misses,observed_hit_rate=hits/max(1,hits+misses),original_fallback=True,full_model_packed=False,expected_pairs=len(selected),archive_matrix_ids=alt.get("native_matrix_ids",[]),reference_seconds=sum(aa[i].get("elapsed_seconds",0) for i in complete),archive_seconds=sum(bb[i].get("elapsed_seconds",0) for i in complete),domain_pairs={d:[sum(aa[i]["domain"]==d for i in complete),sum(aa[i]["domain"]==d and bool(aa[i].get("correct")) for i in complete),sum(bb[i]["domain"]==d and bool(bb[i].get("correct")) for i in complete)] for d in ("logic","math","code","ru","context")})
    checkpoint("k25_pair",rec);return rec
alt=timed_suite("k25_8bit_vector",selected,34,extra_env={"K25_ARCHIVE":paths[8]})
results=[summarize(alt)]
if time.monotonic()+420<full_deadline:
    alt2=timed_suite("k25_7bit_vector",selected[:10],min(12,max(4,(full_deadline-time.monotonic()-420)/60)),extra_env={"K25_ARCHIVE":paths[7]})
    results.append(summarize(alt2))
# Combine with one verified reversible expert archive when time allows.
if time.monotonic()+420<full_deadline and results[0]["hits"]>0:
    phase="k25_moe"
    shard2=next(modeldir/e["path"] for e in manifest if "-00002-of-" in e["path"])
    rr=GGUFReader(str(shard2)); tt=next(t for t in rr.tensors if t.name=="blk.4.ffn_down_exps.weight")
    size=int(tt.n_bytes);assert size==235929600;step=size//512;assert step%18==0
    archive=root/"k25-moe.k22x";h=hashlib.sha256();c=zstd.ZstdCompressor(level=5);d=zstd.ZstdDecompressor()
    with shard2.open("rb") as inp,archive.open("wb") as out:
        inp.seek(int(tt.data_offset));out.write(struct.pack("<4sQIII",b"K22X",size,step,512,18))
        for j in range(512):
            raw=inp.read(step);assert len(raw)==step;h.update(raw)
            plane=np.frombuffer(raw,np.uint8).reshape(-1,18).T.copy().tobytes()
            enc=c.compress(plane);mode=int(len(enc)<len(raw));data=enc if mode else raw
            assert (np.frombuffer(d.decompress(data),np.uint8).reshape(18,-1).T.copy().tobytes() if mode else data)==raw
            out.write(struct.pack("<BI",mode,len(data)));out.write(data)
        out.write(h.digest())
    assert h.hexdigest()=="ed0d09809a6cdc93529a434f2dfa64b63bf6d63bb1094291f986470041584ebc"
    checkpoint("k25_moe_archive",dict(source_bytes=size,archive_bytes=archive.stat().st_size,exact=True))
    mixed=timed_suite("k25_combined",selected[:2],8,extra_env={"K25_ARCHIVE":paths[8],"K22_TARGET":"1","K22_CACHE_MIB":"32","K22_A0":str(archive)})
    results.append(summarize(mixed))
r["k25"]={"samples":records,"pairs":results,"native_ple_verified":any(x["hits"]>0 and x["paired"]>0 for x in results),"full_model_packed":False}
checkpoint("k25_summary",r["k25"])
