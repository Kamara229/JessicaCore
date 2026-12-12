"""Pinned AD3 selection and source integrity, new bounded run state."""
from ad1_restore import AD,FCO,A
from sfl_recover import api,download,sha,P,E
from fco_restore import extract
from pathlib import Path
import json,os,shutil,re,tempfile
SOURCE=(16428595077,"3bcf1b01fefe42a54184f2cc79b5802a95dfc4e4d7bbe9d49536070cbce793aa",48552222416,"58c0f4122a0842f6e65f6f37f6238055b1705a10")
AD3="0d83630b7edca233abf37201903c54a6fceb3a42fb757b69b4b4e7a0d59d0df9"
def main():
 req=Path("research/calibri3/runner/NFM_REQUEST.json");r=json.loads(req.read_text())
 assert r["budget_minutes"]==180 and r["ad3_sha"]==AD3 and r["source_artifact"]==SOURCE[0] and r["train_only"] and not r["allow_production_promotion"]
 assert r["parent_sha"]==P and r["seed_sha"]==E
 source=json.loads(api(f"/actions/runs/{SOURCE[2]}"));assert source["head_sha"]==SOURCE[3] and source["status"]=="completed" and source["conclusion"]=="success"
 extract(download(*AD),Path("ad1-source"));extract(download(*FCO),Path("ad1-fco-source"))
 src=Path("nfm-source");extract(download(*SOURCE),src)
 report=json.loads((src/"sequential/FINAL_REPORT.json").read_text());s=report["selected"];assert s["sha"]==AD3 and s["full"] and s["guard_pass"] and s["generation_rows"]==568 and report["train_only"] and report["accepted_research"] is None
 path=src/s["patch"];assert path.resolve().is_relative_to(src.resolve())
 prop=json.loads((path/"PROPOSAL.json").read_text());assert prop["trial_sha"]==AD3 and prop["patch_sha"]==sha((path/"PATCH.json").read_bytes())
 o=Path("ad1-state");o.mkdir(exist_ok=True)
 run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);head=os.environ["GITHUB_SHA"]
 identity=dict(request_sha=sha(req.read_bytes()),head=head,run=run,source_sha=SOURCE[1],ad1=A,ad3=AD3,ad3_ce=s["ce"],parent=P,seed=E)
 if attempt==1:
  old=json.loads((src/"IDENTITY.json").read_text());assert old["ad1"]==A and old["parent"]==P and old["seed"]==E
  old["deadline"]=int(os.environ["SEQ_DEADLINE"]);(o/"IDENTITY.json").write_text(json.dumps(old,sort_keys=True)+"\n")
  identity["deadline"]=old["deadline"];(o/"NFM_IDENTITY.json").write_text(json.dumps(identity,sort_keys=True)+"\n")
  shutil.copytree(path,o/"AD3_patch")
  shutil.copytree(src/s["gen"],o/"AD1_generation")
  for k in ("legacy","school"):
   g=path.parent.parent/"guards"/path.name/k
   p=json.loads((g/"PROGRESS.json").read_text());assert p["trial_sha"]==AD3 and p["status"]=="pass" and p["full"] and p["lost"]==p["reserve_fail"]==0 and p["parent_sha"]==P
   shutil.copytree(g,o/"AD3_guard"/k)
 else:
  items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"];opts=[]
  for a in items:
   m=re.fullmatch(r"nfm-(\d+)-(\d+)",a["name"])
   if m and int(m[1])<attempt and not a["expired"]:opts.append((int(m[1]),int(m[2]),a))
  assert opts
  for _,_,a in sorted(opts,key=lambda x:x[:2],reverse=True):
   with tempfile.TemporaryDirectory() as td:
    try:
     q=Path(td);extract(download(a["id"],a["digest"].removeprefix("sha256:"),run,head),q)
     old=json.loads((q/"NFM_IDENTITY.json").read_text());assert all(old[k]==v for k,v in identity.items())
     shutil.copytree(q,o,dirs_exist_ok=True);break
    except (AssertionError,ValueError,KeyError,OSError) as exc:print("NFM_CHECKPOINT_REJECTED",str(exc),flush=True)
  else:raise RuntimeError("no verified checkpoint")
 print("NFM_RESTORED_EXACT_AD3",AD3,s["ce"],flush=True)
if __name__=="__main__":main()
