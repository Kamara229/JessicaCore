"""Resume the exact failed AD1 calculation, never recalculate completed E3/AD1 work."""
from ad1_restore import AD,FCO,A
from sfl_recover import api,download,sha,P,E
from fco_restore import extract
from pathlib import Path
import json,os,re,tempfile,shutil
SOURCE=(16404352062,"7ff6a7843c2664a717a2313bf5e9b0fdf6f35991fc2faae4dfa8163f8daf4522",48534472913,"d848825e032737f3ef722982958cddd07c962915")
def main():
 req=Path("research/calibri3/runner/SEQUENTIAL_REQUEST.json");r=json.loads(req.read_text())
 assert r["budget_minutes"]==240 and r["ad1_sha"]==A and r["source_artifact"]==SOURCE[0] and r["train_only"] and not r["allow_production_promotion"]
 assert r["parent_sha"]==P and r["seed_sha"]==E
 source=json.loads(api(f"/actions/runs/{SOURCE[2]}"))
 assert source["head_sha"]==SOURCE[3] and source["status"]=="completed" and source["conclusion"]=="failure"
 extract(download(*AD),Path("ad1-source"));extract(download(*FCO),Path("ad1-fco-source"))
 o=Path("ad1-state");o.mkdir(exist_ok=True)
 run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);head=os.environ["GITHUB_SHA"]
 identity=dict(request_sha=sha(req.read_bytes()),head=head,run=run,source_sha=SOURCE[1],ad1=A,parent=P,seed=E)
 if attempt==1:
  extract(download(*SOURCE),o)
  old=json.loads((o/"IDENTITY.json").read_text());assert old["head"]==SOURCE[3] and old["run"]==SOURCE[2] and old["ad1"]==A and old["parent"]==P and old["seed"]==E
  report=json.loads((o/"FINAL_REPORT.json").read_text())
  assert report["ad1_generation"]["full"] and report["ad1_generation"]["rows"]==568 and report["gradient_batches"]=={"legacy":36,"school":108}
  assert report["objectives"]["sha"]==sha((o/"objectives/OBJECTIVES.npz").read_bytes()) and report["objectives"]["ad1"]==A
  assert len(report["descendants"])==4 and all(x["proposal"]["status"]=="candidate_exported" and x["proposal"]["actual_optimization_parent"]==A for x in report["descendants"])
  assert not report["candidate_accepted"] and report["train_only"]
  for x in report["descendants"]:
   d=o/"proposals"/x["name"];assert sha((d/"PATCH.json").read_bytes())==x["proposal"]["patch_sha"] and json.loads((d/"PATCH.json").read_text())["trial_sha"]==x["proposal"]["trial_sha"]
  old["deadline"]=int(os.environ["SEQ_DEADLINE"]);(o/"IDENTITY.json").write_text(json.dumps(old,sort_keys=True)+"\n")
  identity["deadline"]=old["deadline"];(o/"SEQUENTIAL_IDENTITY.json").write_text(json.dumps(identity,sort_keys=True)+"\n")
 else:
  items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"];opts=[]
  for a in items:
   m=re.fullmatch(r"seq-(\d+)-(\d+)",a["name"])
   if m and int(m[1])<attempt and not a["expired"]:opts.append((int(m[1]),int(m[2]),a))
  assert opts,"No durable checkpoint for retry"
  for _,_,a in sorted(opts,key=lambda x:x[:2],reverse=True):
   with tempfile.TemporaryDirectory() as td:
    try:
     q=Path(td);extract(download(a["id"],a["digest"].removeprefix("sha256:"),run,head),q)
     old=json.loads((q/"SEQUENTIAL_IDENTITY.json").read_text());assert all(old[k]==v for k,v in identity.items())
     shutil.copytree(q,o,dirs_exist_ok=True);break
    except (AssertionError,ValueError,KeyError,OSError) as exc:print("SEQ_CHECKPOINT_REJECTED",str(exc),flush=True)
  else:raise RuntimeError("no verified checkpoint")
 print("SEQ_RESTORED_EXACT_AD1",SOURCE[0],SOURCE[1],flush=True)
if __name__=="__main__":main()
