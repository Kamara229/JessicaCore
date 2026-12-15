"""Restore pinned FCO science and verified adaptive checkpoints."""
from sfl_recover import api,download,sha,P,E,OBJECTIVES
from fco_restore import extract
from pathlib import Path
import os,json,re,time,tempfile,shutil
SOURCE=(16346680419,"23b21eb978121f12822c784b7f500b5500cc1578c1e14f17924929534e698e24",48406470160,"cb1a2b220df554ed54c80eac760dfff68a517c24")
def main():
 req=Path("research/calibri3/runner/ADAPTIVE_REQUEST.json");r=json.loads(req.read_text())
 assert r["budget_minutes"]==120 and r["train_only"] and not r["allow_promotion"] and r["parent_sha"]==P and r["seed_sha"]==E and r["source_artifact"]==SOURCE[0]
 run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);head=os.environ["GITHUB_SHA"]
 identity=dict(schema=1,request_sha=sha(req.read_bytes()),head=head,source_sha=SOURCE[1],parent=P,seed=E,run=run)
 raw=download(*SOURCE);source=Path("adaptive-source");extract(raw,source)
 s=json.loads((source/"SOURCE.json").read_text());g=json.loads((source/"FINAL_REPORT.json").read_text())
 assert s["head"]==SOURCE[3] and s["parent"]==P and s["seed"]==E and s["objectives_sha"]==OBJECTIVES
 assert g["status"]=="completed" and not g["candidate_accepted"] and not g["gqm"]["incomplete_models"] and g["gqm"]["planned_prompts"]==284
 assert sha((source/"objectives.zip").read_bytes())==OBJECTIVES
 out=Path("adaptive-state");out.mkdir(exist_ok=True)
 if attempt>1:
  items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"];opts=[]
  for a in items:
   m=re.fullmatch(r"adaptive-(\d+)-(\d+)",a["name"])
   if m and int(m[1])<attempt and not a["expired"]:opts.append((int(m[1]),int(m[2]),a))
  assert opts,"No durable checkpoint for retry"
  for _,_,a in sorted(opts,key=lambda x:x[:2],reverse=True):
   with tempfile.TemporaryDirectory() as td:
    try:
     p=Path(td);extract(download(a["id"],a["digest"].removeprefix("sha256:"),run,head),p)
     old=json.loads((p/"IDENTITY.json").read_text());assert {k:old[k] for k in identity}==identity
     shutil.copytree(p,out,dirs_exist_ok=True);break
    except (AssertionError,ValueError,KeyError,OSError) as exc:print("ADAPTIVE_REJECT_CHECKPOINT",a["id"],str(exc),flush=True)
  else:raise RuntimeError("no valid checkpoint")
 else:
  assert not (out/"IDENTITY.json").exists()
  identity["deadline"]=int(os.environ["ADAPTIVE_DEADLINE"])
  (out/"IDENTITY.json").write_text(json.dumps(identity,sort_keys=True)+"\n")
 print("ADAPTIVE_SOURCE_VERIFIED",SOURCE[0],SOURCE[1],flush=True)
if __name__=="__main__":main()
