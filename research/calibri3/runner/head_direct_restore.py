"""Pin exact AD4 and unfinished AD5, never alter frozen portable inputs."""
from sfl_recover import api,download,sha,P,E
from fco_restore import extract
from pathlib import Path
import json,os,shutil
SOURCE=(16452068636,"f738f2f34eedbb42725e439fdcb86f1fd34c0b0fa2c636aa9d93eb765b718333",48604875413,"1e269d069ef54f4f05a464997d05a2cc71152f5c")
A4="b33e521a630631318453ad1d7600a2b685c2162fb7e453173916701714ac4d59"
A5="d8a664238449d6aaf762097a0ffe269f02152c555c299908ede07c99c4d66243"
def main():
 req=Path("research/calibri3/runner/HEAD_DIRECT_REQUEST.json");r=json.loads(req.read_text())
 assert r["budget_minutes"]==240 and r["ad4_sha"]==A4 and r["ad5_sha"]==A5 and r["source_artifact"]==SOURCE[0] and r["train_only"] and not r["production_promotion"]
 assert int(os.environ["GITHUB_RUN_ATTEMPT"])==1,"New attempt requires explicit checkpoint migration; do not renew budget"
 meta=json.loads(api(f"/actions/runs/{SOURCE[2]}"));assert meta["head_sha"]==SOURCE[3] and meta["status"]=="completed" and meta["conclusion"]=="success"
 src=Path("direct-source");extract(download(*SOURCE),src)
 report=json.loads((src/"nfm/FINAL_REPORT.json").read_text());s=report["selected"];assert s["sha"]==A4 and s["full"] and s["guard_pass"] and s["generation_rows"]==568 and report["train_only"]
 q=[t["qualification"] for rr in report["rounds"] for t in rr["trials"] if t.get("qualification",{}).get("sha")==A5];assert len(q)==1 and q[0]["guard_pass"] and not q[0]["full"]
 out=Path("direct-state");out.mkdir()
 for label,v in (("AD4",s),("AD5",q[0])):
  p=src/v["patch"];assert p.resolve().is_relative_to(src.resolve())
  pr=json.loads((p/"PROPOSAL.json").read_text());assert pr["trial_sha"]==v["sha"] and pr["patch_sha"]==sha((p/"PATCH.json").read_bytes())
  shutil.copytree(p,out/label)
  for k in ("legacy","school"):
   g=p.parent.parent/"guards"/p.name/k;a=json.loads((g/"PROGRESS.json").read_text())
   assert a["status"]=="pass" and a["full"] and a["trial_sha"]==v["sha"] and a["parent_sha"]==P and a["lost"]==a["reserve_fail"]==0
   shutil.copytree(g,out/label/"guards"/k)
 shutil.copytree(src/s["gen"],out/"AD4_generation")
 (out/"IDENTITY.json").write_text(json.dumps(dict(source=SOURCE[1],ad4=A4,ad5=A5,parent=P,seed=E,ad4_ce=s["ce"],ad5_ce=q[0]["ce"],deadline=int(os.environ["DIRECT_DEADLINE"]),head=os.environ["GITHUB_SHA"],request_sha=sha(req.read_bytes())),sort_keys=True)+"\n")
 print("DIRECT_AD4_AD5_PINNED",A4,A5,flush=True)
if __name__=="__main__":main()
