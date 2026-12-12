"""Pin the completed SFL run; never evaluate an unqualified new candidate."""
from sfl_recover import api,download,safe_extract,P,E,OBJECTIVES
from pathlib import Path
import json,re,os
RUN=48380201670
HEAD="044e5e7ece18f382c3a02bd182c588c576102eb1"
def main():
 d=Path("gqm-state");d.mkdir(exist_ok=True)
 req=json.loads(Path("research/calibri3/runner/GQM_REQUEST.json").read_text())
 assert req["source_run"]==RUN and req["source_head"]==HEAD and req["budget_minutes"]==60
 assert req["train_only"] and not req["allow_promotion"] and req["allow_public_research_artifacts"]
 r=json.loads(api(f"/actions/runs/{RUN}"))
 assert r["head_sha"]==HEAD and r["status"]=="completed"
 source=dict(run=RUN,head=HEAD,conclusion=r["conclusion"],artifact=None,eligible=[])
 if r["conclusion"]=="success":
  items=json.loads(api(f"/actions/runs/{RUN}/artifacts?per_page=100"))["artifacts"]
  a=[a for a in items if a["name"]==f'sfl-resume-{r["run_attempt"]}-99' and not a["expired"]]
  assert len(a)==1
  a=a[0];digest=a["digest"].removeprefix("sha256:")
  safe_extract(download(a["id"],digest,RUN,HEAD),Path("sfl-source"))
  p=Path("sfl-source");rr=json.loads((p/"proposals/RESUME_REPORT.json").read_text())
  assert rr["parent_sha"]==P and rr["seed_sha"]==E and rr["objectives_sha"]==OBJECTIVES
  report=json.loads((p/"generation/REPORT.json").read_text())
  assert report["status"] in ("completed","no_dual_guard_pass") and not report["candidate_accepted"]
  for x in sorted((p/"proposals").glob("trial_*")):
   g=[json.loads((p/"guards"/x.name/k/"PROGRESS.json").read_text()) for k in ("legacy","school")]
   if all(a["status"]=="pass" and a["full"] and a["lost"]==a["reserve_fail"]==0 and not a["candidate_accepted"] and a["parent_sha"]==P for a in g):
    assert sum(a["protected"] for a in g)==2240
    assert g[0]["trial_sha"]==g[1]["trial_sha"]
    source["eligible"].append(dict(name=x.name,sha=g[0]["trial_sha"]))
  source["artifact"]={"id":a["id"],"sha256":digest,"generation_status":report["status"]}
 else:
  print("SFL_NOT_SUCCESSFUL: baseline-only diagnostics",flush=True)
 (d/"SOURCE.json").write_text(json.dumps(source,indent=2)+"\n")
 attempt=int(os.environ["GITHUB_RUN_ATTEMPT"])
 if attempt>1:
  run=int(os.environ["GITHUB_RUN_ID"])
  items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
  opts=[]
  for a in items:
   m=re.fullmatch(r"gqm-(\d+)-(\d+)",a["name"])
   if m and int(m[1])<attempt and not a["expired"]:opts.append((int(m[1]),int(m[2]),a))
  if opts:
   import tempfile,shutil
   a=max(opts,key=lambda x:x[:2])[2]
   with tempfile.TemporaryDirectory() as td:
    old=Path(td);safe_extract(download(a["id"],a["digest"].removeprefix("sha256:"),run,os.environ["GITHUB_SHA"]),old)
    assert json.loads((old/"SOURCE.json").read_text())==source
    for p in old.glob("batch_*.json"):shutil.copy2(p,d/p.name)
 print("GQM_SOURCE",json.dumps(source),flush=True)
if __name__=="__main__":main()
