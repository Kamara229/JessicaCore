"""Original QMoE GPTQ + dictionary encoding applied to a dense 134.5M model.
No QMoE2 custom optimizer, no bridge, no training. CPU reference port.
Original GPTQ source unchanged except conditional CUDA synchronization.
All unique weight matrices, including tied embedding/output, are accounted for.
"""
import json,os,math,time,hashlib,zipfile,ctypes,subprocess
from pathlib import Path
import numpy as np
import torch as T
import torch.nn.functional as F
from transformers import AutoModelForCausalLM,AutoTokenizer
from huggingface_hub import snapshot_download
from gptq import batch_gptq
from quant import Quantizer
from dictionary import setup
T.set_num_threads(2);T.manual_seed(20261211)
ROOT=Path(os.environ["GITHUB_WORKSPACE"]);OUT=ROOT/"qmoe-exact-result";OUT.mkdir(exist_ok=True)
P=OUT/"packed";P.mkdir(exist_ok=True)
REQ=json.loads((ROOT/"research/calibri3/runner/QMOE_EXACT_REQUEST.json").read_text())
MODEL=REQ["model"];REV=REQ["revision"];DEAD=int(os.environ["DIRECT_DEADLINE"])
def left():return DEAD-time.time()
def sha(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def save(obj):
 p=OUT/"REPORT.json";q=p.with_suffix(".tmp");q.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True));os.replace(q,p)
# Fixed pilot calibration corpus. Real token activations, not artificial random Hessians.
# Not the original C4 10,000-example calibration, due to the small CPU budget.
CAL=[
"The history of science is a record of experiments, observations, and explanations. A good theory makes predictions that can be tested. Researchers compare their measurements to the predictions and revise the theory when evidence requires it.",
"Water circulates through the atmosphere, land, rivers, and oceans. Solar energy drives evaporation. Water vapor cools and condenses into clouds, and precipitation returns water to the surface.",
"Language models predict the next token based on preceding tokens. A transformer processes a sequence using attention and feed-forward layers. A token can represent a word, part of a word, or punctuation.",
"To make a vegetable soup, wash the vegetables, cut them into small pieces, and cook them in water or broth. Add salt and herbs to taste. Serve when the vegetables are tender.",
"A small town has a library, a school, a market, and a park. Children walk to school in the morning. The librarian helps visitors find books and information.",
"The Earth's orbit around the Sun takes approximately one year. The tilt of Earth's rotational axis causes seasonal changes in daylight and temperature. The Moon reflects sunlight.",
"Question: What is the capital of France? Answer: Paris. Question: What is two plus three? Answer: Five. Explain why plants need sunlight. Plants use energy from sunlight to make sugars.",
"Python functions receive arguments and return values. A loop repeats a block of instructions. A dictionary maps keys to values. A program should handle unexpected inputs.",
"Русский язык обладает развитой системой падежей. Слова в предложении согласуются между собой. Существительное обозначает предмет, глагол обозначает действие.",
"Сегодня утром Анна пошла в магазин. Она купила хлеб и молоко. После магазина Анна вернулась домой и приготовила завтрак.",
"Мальчик читает книгу. Девочка рисует картину. Учитель объясняет задачу. Врач осматривает пациента. Повар готовит обед.",
"Вода необходима живым организмам. Растения получают воду из почвы через корни. В природе вода постоянно переходит из одного состояния в другое.",
"Вопрос: сколько будет два плюс два? Ответ: четыре. Вопрос: какая столица России? Ответ: Москва. Напиши предложение о кошке. Кошка спит на диване.",
"Компьютер состоит из различных компонентов. Процессор выполняет инструкции, оперативная память хранит данные, а накопитель сохраняет файлы.",
"Солнце освещает Землю. Ночью на небе можно увидеть звёзды и Луну. Зимой дни становятся короче, а летом длиннее.",
"Путешественники отправились в горы. Они взяли карту, тёплую одежду и воду. Вечером группа разбила лагерь около реки."
]
TEST=[
("What is the capital of France?","Paris."),
("How many legs does a cat have?","Four."),
("Complete the sentence: The sun rises in the","east."),
("Write a short sentence about a dog.","A dog runs in the park."),
("Сколько будет три плюс два?","Пять."),
("Напиши предложение о девочке, которая читает книгу.","Девочка читает книгу."),
("Кто: Врач. Действие: берёт. Объект: ручку. Напиши одно предложение.","Врач берёт ручку."),
("Объясни, зачем растениям нужна вода.","Вода необходима для роста растений.")
]
@T.no_grad()
def evaluation(m,t):
 out=[];losses=[];cnt=0
 for prompt,ref in TEST:
  x=t.apply_chat_template([dict(role="user",content=prompt)],tokenize=True,add_generation_prompt=True,return_tensors="pt")
  ids=m.generate(x,attention_mask=T.ones_like(x),do_sample=False,max_new_tokens=24,pad_token_id=t.eos_token_id)
  text=t.decode(ids[0,x.shape[1]:],skip_special_tokens=True)
  y=T.tensor([t.encode(ref,add_special_tokens=False)+[t.eos_token_id]])
  allids=T.cat((x,y),1);z=m(allids,use_cache=False).logits[:,x.shape[1]-1:-1]
  ce=F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten(),reduction="sum")
  losses.append(float(ce));cnt+=y.numel()
  out.append(dict(prompt=prompt,reference=ref,text=text))
 return dict(ce=sum(losses)/cnt,target_tokens=cnt,examples=out)
def capture(m,modules,seq):
 hs={};ns={};hooks=[]
 for name,mod in modules.items():
  def hook(mod,inp,name=name):
   x=inp[0].detach().float().reshape(-1,inp[0].shape[-1]);h=x.T@x
   hs[name]=hs.get(name,0)+h;ns[name]=ns.get(name,0)+len(x)
  hooks.append(mod.register_forward_pre_hook(hook))
 with T.no_grad():
  for x in seq:m(x,use_cache=False)
 for h in hooks:h.remove()
 return hs,ns
def rawbf(v):return v.contiguous().bfloat16().view(T.int16).numpy().astype("<i2").tobytes()
def encode(name,w,idx,trie,dec,lib):
 # Original QMoE dictionary: 0=zero, 1=negative, 2=positive;
 # physical min/max BF16 per row, offsets int32, codewords uint16.
 q=w.bfloat16().float().contiguous();rows,width=q.shape;assert width%2==0
 lo=T.minimum(q.min(1).values,T.zeros(rows));hi=T.maximum(q.max(1).values,T.zeros(rows))
 v=T.where(q<0,1,T.where(q>0,2,0)).to(T.uint8).numpy()
 reconstructed=T.where(T.from_numpy(v)==1,lo[:,None],T.where(T.from_numpy(v)==2,hi[:,None],0.))
 assert T.equal(q,reconstructed)
 buf=np.empty(rows*(width//2),dtype=np.uint16);offset=np.empty(rows+1,np.int32)
 n=lib.pack_verify(trie,dec,v,rows,width,buf,offset);assert 0<n<=buf.size
 p=P/f"{idx:03d}.sub1"
 # Shapes/names are held in the physical manifest; dictionary counted once.
 with p.open("wb") as f:f.write(offset.astype("<i4").tobytes());f.write(rawbf(T.stack((lo,hi),1)));f.write(buf[:n].astype("<u2").tobytes())
 assert p.stat().st_size==4*(rows+1)+4*rows+2*n
 return dict(name=name,path=p.name,shape=[rows,width],parameters=rows*width,bytes=p.stat().st_size,bpp=8*p.stat().st_size/(rows*width),zero_fraction=float((v==0).mean()),codewords=n,sha256=sha(p),roundtrip=True)
def quantize(name,w,H,idx,trie,dec,lib):
 qr=Quantizer();qr.configure(1.5,sym=False)
 q=batch_gptq(w.detach()[None],H[None].clone(),qr,blocksize=128,percdamp=.1,groupsize=-1,actorder=False)[0]
 q=q.bfloat16().float()
 a=encode(name,q,idx,trie,dec,lib)
 with T.no_grad():w.copy_(q)
 return a
def main():
 assert REQ["budget_minutes"]==15 and REQ["train_only"] and not REQ["production_promotion"]
 report=dict(status="loading",model=MODEL,revision=REV,method="Original QMoE batch GPTQ and fixed dictionary; dense CPU adaptation",source_blobs=REQ["source_blobs"],target_bpp=.8,calibration="16 fixed English/Russian pilot texts, not original 10000 C4 examples",matrices=[],limitations="All dense matrices quantized, unlike original expert-only QMoE; tied embedding uses Hessian of its output projection. Original CUDA kernel replaced by exact CPU dictionary pack/verify. No claim of identical model/task quality.")
 save(report)
 modeldir=snapshot_download(MODEL,revision=REV,allow_patterns=["*.safetensors","config.json","generation_config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt"],max_workers=2)
 assert Path(modeldir).name==REV
 t=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
 m=AutoModelForCausalLM.from_pretrained(modeldir,local_files_only=True,torch_dtype=T.float32,attn_implementation="eager").eval()
 for v in m.parameters():v.requires_grad_(False)
 n=sum(v.numel() for v in m.parameters());assert n==134515008
 report.update(parameters=n,target_bytes=math.floor(.8*n/8),source=evaluation(m,t));save(report)
 seq=[T.tensor([t.encode(s,add_special_tokens=False)]) for s in CAL]
 assert all(x.numel()>10 for x in seq)
 dec,trie=setup();dec=np.ascontiguousarray(dec.numpy(),dtype=np.int32);trie=np.ascontiguousarray(trie.numpy(),dtype=np.int32)
 assert dec.size==2*65536 and trie.shape==(65537,9)
 (P/"dictionary.bin").write_bytes(dec.astype("<i4").tobytes())
 so=OUT/"pack.so";subprocess.run(["c++","-O3","-shared","-fPIC",str(Path(__file__).parent/"pack.cpp"),"-o",str(so)],check=True)
 lib=ctypes.CDLL(str(so));lib.pack_verify.restype=ctypes.c_int
 nd=np.ctypeslib.ndpointer
 lib.pack_verify.argtypes=[nd(np.int32,flags="C_CONTIGUOUS"),nd(np.int32,flags="C_CONTIGUOUS"),nd(np.uint8,flags="C_CONTIGUOUS"),ctypes.c_int,ctypes.c_int,nd(np.uint16,flags="C_CONTIGUOUS"),nd(np.int32,flags="C_CONTIGUOUS")]
 # Collect Hessians per transformer block on the already quantized prefix.
 # Capture from seven linear modules, then GPTQ sequentially within each block.
 names={id(v):k for k,v in m.named_parameters()};seen=set()
 def process(name,mod,H):
  v=mod.weight;key=names[id(v)];assert id(v) not in seen;seen.add(id(v))
  a=quantize(key,v,H,len(report["matrices"]),trie,dec,lib);report["matrices"].append(a)
  report.update(status="quantizing",quantized_parameters=sum(x["parameters"] for x in report["matrices"]),packed_matrix_bytes=sum(x["bytes"] for x in report["matrices"]),remaining_seconds=max(0,int(left())));save(report)
  print("QMOE_MATRIX",key,a["bpp"],a["zero_fraction"],flush=True)
 for i,layer in enumerate(m.model.layers):
  if left()<100:report["status"]="partial_budget";save(report);return
  mods={k:v for k,v in layer.named_modules() if isinstance(v,T.nn.Linear)}
  hs,ns=capture(m,mods,seq)
  for k,v in mods.items():
   if left()<75:report["status"]="partial_budget";save(report);return
   process(k,v,hs.pop(k)*(2/max(1,ns[k])))
 # For a tied embedding/lm_head, use actual output activations and quantize once.
 out=m.get_output_embeddings();emb=m.get_input_embeddings();assert out.weight is emb.weight
 hs,ns=capture(m,{"out":out},seq);process("out",out,hs["out"]*(2/max(1,ns["out"])))
 small=[]
 for name,v in m.named_parameters():
  if id(v) in seen:continue
  assert v.ndim!=2,(name,v.shape)
  p=P/f"norm-{len(small)}.bf16";p.write_bytes(rawbf(v))
  small.append(dict(name=name,path=p.name,shape=list(v.shape),parameters=v.numel(),bytes=p.stat().st_size,sha256=sha(p)))
  with T.no_grad():v.copy_(v.bfloat16().float())
 assert sum(x["parameters"] for x in report["matrices"]+small)==n
 manifest=dict(model=MODEL,revision=REV,format="QMoE dictionary greedy pair codec CPU port",dictionary="dictionary.bin",matrices=report["matrices"],small=small,tied_embeddings=True)
 (P/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,separators=(",",":")))
 # Actual container size, not entropy estimate. Include dictionary and all metadata.
 archive=OUT/"model.qmoe"
 with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED) as z:
  for p in sorted(P.iterdir()):z.write(p,p.name)
 with zipfile.ZipFile(archive) as z:assert z.testzip() is None
 b=archive.stat().st_size;report.update(status="packed",physical_bytes=b,bpp=8*b/n,goal_met=b<=report["target_bytes"],sha256=sha(archive),small=small,dictionary_bytes=(P/"dictionary.bin").stat().st_size);save(report)
 report["compressed"]=evaluation(m,t);report["status"]="complete";save(report)
 print("QMOE_EXACT_RESULT",json.dumps({k:report[k] for k in ("status","parameters","physical_bytes","bpp","goal_met","source","compressed")},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
