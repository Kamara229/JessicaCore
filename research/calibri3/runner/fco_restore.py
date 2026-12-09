"""Content-addressed overnight checkpoint restoration, with fail-closed provenance."""
from sfl_recover import api,download,sha,BRANCH,P,E,OBJECTIVES
from pathlib import Path,PurePosixPath
import json,os,io,zipfile,stat,re,sys,tempfile,shutil
D=Path("fco-state")
SFL=(16327910013,"85dfcf49e8f7984c158ba2149e09c6131b98aaaa1fbb70b2361ecc4688547f9d",48380201670,"044e5e7ece18f382c3a02bd182c588c576102eb1")
GQM=(16330242357,"343070929e86b3879efdaacb5c3233c91c98b307d1adc5d8bddc30926780e539",48384583889,"a366c8c618093d1a7125a34a91325c53bd7669fd")
def extract(raw,d):
 d.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  assert len(z.infolist())<30000 and sum(i.file_size for i in z.infolist())<500_000_000
  seen=set()
  for i in z.infolist():
   p=PurePosixPath(i.filename)
   assert not p.is_absolute() and ".." not in p.parts and "\\" not in i.filename and not stat.S_ISLNK(i.external_attr>>16)
   if i.is_dir() or p.suffix==".tmp":continue
   assert p.suffix in (".json",".npz",".zip") and p not in seen;seen.add(p)
   b=z.read(i);q=d.joinpath(*p.parts);q.parent.mkdir(parents=True,exist_ok=True)
   if p.suffix==".json":json.loads(b)
   q.write_bytes(b)
def restore(stage):
 req=json.loads(Path("research/calibri3/runner/FCO_REQUEST.json").read_text())
 assert req["schema"]==1 and req["budget_minutes"]==480 and req["train_only"] and not req["allow_promotion"] and req["allow_public_research_artifacts"]
 assert req["parent_sha"]==P and req["seed_sha"]==E and req["sfl_artifact"]==SFL[0] and req["gqm_artifact"]==GQM[0]
 run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);head=os.environ["GITHUB_SHA"]
 items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"];opts=[]
 for a in items:
  m=re.fullmatch(r"fco-(\d+)-(\d+)-(\d+)",a["name"])
  if not m or a["expired"]:continue
  t,s,c=map(int,m.groups())
  if s<stage or (s==stage and t<attempt):opts.append((s,t,c,a))
 D.mkdir(exist_ok=True)
 if opts:
  # Recover most advanced verified checkpoint, never silently accept corruption.
  for s,t,c,a in sorted(opts,key=lambda x:x[:3],reverse=True):
   try:
    with tempfile.TemporaryDirectory() as td:
     q=Path(td);extract(download(a["id"],a["digest"].removeprefix("sha256:"),run,head),q)
     if not (q/"SOURCE.json").exists():continue
     source=json.loads((q/"SOURCE.json").read_text());assert source["request_sha"]==sha(Path("research/calibri3/runner/FCO_REQUEST.json").read_bytes()) and source["head"]==head
     if stage>1:assert (q/f"STAGE_{stage-1}.json").exists()
     shutil.copytree(q,D,dirs_exist_ok=True)
    print("FCO_RESTORED",a["name"],a["id"],flush=True);break
   except (AssertionError,ValueError,KeyError,zipfile.BadZipFile,OSError) as exc:
    print("FCO_CHECKPOINT_REJECTED",a["id"],str(exc),flush=True)
  else:raise RuntimeError("no valid required checkpoint")
 if stage>1:assert (D/f"STAGE_{stage-1}.json").exists(),"prior stage not scientifically complete"
 if not (D/"SOURCE.json").exists():
  assert stage==1
  for x,label in [(SFL,"SFL"),(GQM,"GQM")]:
   with zipfile.ZipFile(io.BytesIO(download(*x))) as z:
    name="generation/REPORT.json" if label=="SFL" else "REPORT.json"
    r=json.loads(z.read(name));assert r["status"]=="completed" and not r["candidate_accepted"]
    if label=="GQM":assert r["planned_prompts"]==284
    (D/(label+"_REPORT.json")).write_text(json.dumps(r,sort_keys=True)+"\n")
  meta=json.loads(api("/actions/artifacts/16273550958"));assert not meta["expired"] and meta["digest"]=="sha256:"+OBJECTIVES and meta["workflow_run"]["head_branch"]==BRANCH
  raw=api("/actions/artifacts/16273550958/zip");assert sha(raw)==OBJECTIVES
  (D/"objectives.zip").write_bytes(raw)
  (D/"SOURCE.json").write_text(json.dumps(dict(request_sha=sha(Path("research/calibri3/runner/FCO_REQUEST.json").read_bytes()),head=head,parent=P,seed=E,objectives_sha=OBJECTIVES,sfl_id=SFL[0],gqm_id=GQM[0]),sort_keys=True)+"\n")
 assert sha((D/"objectives.zip").read_bytes())==OBJECTIVES
 print("FCO_PREFLIGHT_OK",stage,flush=True)
if __name__=="__main__":restore(int(sys.argv[1]))
