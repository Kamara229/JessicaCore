"""Recover exact previous direct run or this night's checkpoint; one absolute 8h budget."""
from sfl_recover import api,download,sha,P,E
from pathlib import Path,PurePosixPath
import json,os,shutil,re,tempfile,zipfile,io,stat,datetime,time
PREV=48642535741
HEAD="9d39c1b35fa6d06236bf3d7f759849f3f216c834"
FALLBACK=(16456420654,"2201d311fbfee4266be27d384bfe5e03b9711dc5aa611e9d870d3b195befd5a3")
A4="b33e521a630631318453ad1d7600a2b685c2162fb7e453173916701714ac4d59"
A5="d8a664238449d6aaf762097a0ffe269f02152c555c299908ede07c99c4d66243"
def extract(raw,d):
 d.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  assert len(z.infolist())<40000 and sum(i.file_size for i in z.infolist())<1000000000
  seen=set()
  for i in z.infolist():
   p=PurePosixPath(i.filename)
   assert not p.is_absolute() and ".." not in p.parts and "\\" not in i.filename and not stat.S_ISLNK(i.external_attr>>16)
   if i.is_dir() or p.suffix==".tmp":continue
   assert (p.suffix in (".json",".npz") or p.name in ("HEAD","EXPANDED_HEAD")) and p not in seen,p
   seen.add(p);q=d.joinpath(*p.parts);q.parent.mkdir(parents=True,exist_ok=True)
   b=z.read(i)
   if p.suffix==".json":json.loads(b)
   q.write_bytes(b)
def read(p):return json.loads(p.read_text())
def check(d):
 i=read(d/"IDENTITY.json");assert i["ad4"]==A4 and i["ad5"]==A5 and i["parent"]==P and i["seed"]==E
 for k,t in (("AD4",A4),("AD5",A5)):
  p=d/k;q=read(p/"PROPOSAL.json")
  assert q["trial_sha"]==t and q["patch_sha"]==sha((p/"PATCH.json").read_bytes())
  for n in ("legacy","school"):
   g=read(p/"guards"/n/"PROGRESS.json");assert g["full"] and g["status"]=="pass" and g["trial_sha"]==t and g["lost"]==g["reserve_fail"]==0
 if (d/"PREPARED.json").exists():
  q=read(d/"PREPARED.json");assert q["head_sha"]==sha((d/"EXPANDED_HEAD").read_bytes()) and q["added_bytes"]==7128
 for p in (d/"cache").rglob("batch_*.json"):
  q=read(p);assert sha(p.with_suffix(".npz").read_bytes())==q["sha"]
 for p in (d/"candidates").glob("*/PROPOSAL.json"):
  q=read(p);assert p.parent.name==q["sha"]==sha((p.parent/"HEAD").read_bytes())
 for p in (d/"training").glob("*/STATE.json"):
  q=read(p);assert q["sha"]==sha((p.parent/"state.npz").read_bytes())
 if (d/"night/STATE.json").exists():
  q=read(d/"night/STATE.json")
  if q.get("master"):
   m=d/q["master"]["path"];assert m.resolve().is_relative_to(d.resolve()) and q["master"]["sha"]==sha(m.read_bytes())
def main():
 req=Path("research/calibri3/runner/HEAD_NIGHT_REQUEST.json");r=read(req)
 assert r["budget_minutes"]==480 and r["source_run"]==PREV and r["train_only"] and not r["production_promotion"]
 run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);head=os.environ["GITHUB_SHA"];stage=int(os.environ["NIGHT_STAGE"])
 m=json.loads(api(f"/actions/runs/{run}"));assert m["head_sha"]==head
 start=int(datetime.datetime.fromisoformat(m["created_at"].replace("Z","+00:00")).timestamp())
 # Queue time is included: the active previous run already uses this overnight window.
 hard=start+480*60;soft=hard-8*60
 identity=dict(run=run,head=head,request_sha=sha(req.read_bytes()),start=start,hard=hard,deadline=soft,source_run=PREV,parent=P,seed=E)
 if stage==1 and attempt==1:
  m=json.loads(api(f"/actions/runs/{PREV}"));assert m["head_sha"]==HEAD and m["status"]=="completed"
  a=json.loads(api(f"/actions/runs/{PREV}/artifacts?per_page=100"))["artifacts"];opts=[]
  for x in a:
   match=re.fullmatch(r"direct-(\d+)-(\d+)",x["name"])
   if match and not x["expired"]:opts.append((int(match[1]),int(match[2]),x["id"],x["digest"].removeprefix("sha256:")))
  opts=sorted(opts,reverse=True)
  if not any(x[2]==FALLBACK[0] for x in opts):opts.append((1,2,*FALLBACK))
  run0,head0=PREV,HEAD
 else:
  a=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"];opts=[]
  for x in a:
   match=re.fullmatch(r"night-(\d+)-(\d+)-(\d+)",x["name"])
   if match and not x["expired"]:
    t,s,b=map(int,match.groups())
    if s<stage or (s==stage and t<attempt):opts.append((s,t,x["id"],x["digest"].removeprefix("sha256:"),b))
  opts=[(t,s,aid,dig) for s,t,aid,dig,b in sorted(opts,key=lambda x:(x[0],x[1],x[4]),reverse=True)]
  run0,head0=run,head
 assert opts,"No valid predecessor artifacts found"
 out=Path("direct-state")
 for _,_,aid,dig in opts:
  try:
   with tempfile.TemporaryDirectory() as td:
    q=Path(td)/"checkpoint";extract(download(aid,dig,run0,head0),q);check(q)
    if run0==run:assert read(q/"NIGHT_IDENTITY.json")==identity
    else:
     assert read(q/"IDENTITY.json")["head"]==HEAD
     (q/"NIGHT_IDENTITY.json").write_text(json.dumps(identity,sort_keys=True)+"\n")
    if out.exists():shutil.rmtree(out)
    shutil.copytree(q,out)
   print("NIGHT_RESTORED",aid,dig,flush=True)
   break
  except (AssertionError,ValueError,KeyError,zipfile.BadZipFile,OSError) as exc:print("NIGHT_CHECKPOINT_REJECTED",aid,str(exc),flush=True)
 else:raise RuntimeError("No verified durable checkpoint; fail closed")
 # Same previous state, only the execution deadline changes. Preserve source identity.
 i=read(out/"IDENTITY.json");i["deadline"]=soft;(out/"IDENTITY.json").write_text(json.dumps(i,sort_keys=True)+"\n")
 stage_deadline=min(soft,int(os.environ["NIGHT_JOB_STARTED"])+220*60)
 with open(os.environ["GITHUB_ENV"],"a") as f:f.write(f"DIRECT_DEADLINE={stage_deadline}\nNIGHT_HARD={hard}\nNIGHT_GLOBAL_SOFT={soft}\n")
 print("NIGHT_DEADLINES",start,soft,stage_deadline,flush=True)
 with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("work="+("true" if stage_deadline-int(time.time())>=360 else "false")+"\n")
if __name__=="__main__":main()
