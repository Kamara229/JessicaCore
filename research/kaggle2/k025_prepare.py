from pathlib import Path
import sys
batch=int(sys.argv[1]);assert 0<=batch<4
p=Path("k023r_remote.py");s=p.read_text()
def sub(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
tasks=[]
for i in range(10):
    n=21+batch*10+i
    tasks.extend([
        (1,f"math{n}","math",f"Compute {n} * 3 - 7. Only the integer.",str(n*3-7)),
        (1,f"logic{n}","logic",f"All {n} blue boxes are empty. No empty box contains a key. Can a blue box contain a key? Answer yes or no.","no"),
        (1,f"code{n}","code",f"Python: print(sum(range({n}))). Give only the integer.",str(n*(n-1)//2)),
        (1,f"ru{n}","ru",f"Как называется число, следующее за числом {n}? Ответь цифрами.",str(n+1)),
        (1,f"ctx{n}","context",f"В записи номер {n} указан город Казань. В записи {n+1} — Омск. Какой город в записи {n}? Ответь одним словом.","Казань")])
s=sub(s,'            r["benchmark"]={"protocol"',f'            if profile=="ple25":tasks={tasks!r}\n            r["benchmark"]={{"protocol"')
s=sub(s,'            elif profile=="activation":','            elif profile=="ple25":\n'+ '\n'.join('                '+l for l in (f'K25_BATCH={batch}\n'+Path('k025_codec.py').read_text()+'\n'+Path('k025_branch.py').read_text()).splitlines())+'\n            elif profile=="activation":')
# Avoid global statement inside remote module? timed_suite is a function at module scope.
s=sub(s,'                        attempt["ngram_gather_markers"]=', '                        attempt["k25_markers"]=[line[:200] for line in lines if "K25_PLE" in line][-30:]\n                        attempt["ngram_gather_markers"]=')
# Outside the Jupyter kernel: install gguf without replacing the isolated NumPy stack.
s=sub(s,'"-m","pip","install","--quiet","zstandard",str(source/"gguf-py")','"-m","pip","install","--quiet","--no-deps",str(source/"gguf-py")')
compile(s,str(p),'exec');p.write_text(s)
q=Path('k023r_native.py');v=q.read_text().replace('32768','250000')
hook=Path("k025_hook.cpp").read_text()
# append to original patch after ops.cpp write
v+='\n'+f'hook={hook!r}\n'+'''s=ops.read_text()
anchor="static void ggml_compute_forward_get_rows_q("
assert s.count(anchor)==1
s=s.replace(anchor,hook+"\\n"+anchor)
needle="""        dequantize_row_q(
                (const void *) ((char *) src0->data + i01*nb01 + i11*nb02 + i12*nb03),
                     (float *) ((char *)  dst->data + i10*nb1  + i11*nb2  + i12*nb3), nc);"""
assert s.count(needle)==1
s=s.replace(needle,"""        const char * k25_path=std::getenv("K25_ARCHIVE");
        bool k25_hit=k25_path && nc==160 && i11==0 && i12==0 && src0->type==GGML_TYPE_IQ4_NL &&
            (std::strstr(src0->name,"per_layer_token_embd") || ggml_nbytes(src0)==28800138240ULL) &&
            k25_read_row(k25_path,(uint32_t)i01,(float *)((char *)dst->data+i10*nb1+i11*nb2+i12*nb3));
        if(!k25_hit) """+needle.strip())
ops.write_text(s)
'''
compile(v,str(q),'exec');q.write_text(v)
p=Path('k023r_session.py');s=p.read_text().replace('kaggle2-k023r-','kaggle2-k025r-')
s=sub(s,'        return "CAPABILITY_BENCHMARK_RECORDED"','        if os.environ["K2_PROFILE"]=="ple25" and not report.get("k25",{}).get("native_ple_verified"):return "K25_NATIVE_PLE_NOT_VERIFIED"\n        return "CAPABILITY_BENCHMARK_RECORDED"')
bootstrap=Path("k025_bootstrap.py").read_text()
s=sub(s,'        value=execute(code,"json.dumps(r)",seconds+60)',f'        bootstrap={bootstrap!r}\n        wrapper=bootstrap+"\\nr=run_isolated("+repr(code)+","+str(seconds)+")\\n"\n        value=execute(wrapper,"json.dumps(r)",seconds+60)')
compile(s,str(p),'exec')
p.write_text(s)
