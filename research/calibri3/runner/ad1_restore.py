"""Verify exact selected lineage and resume only its checkpoints."""
from sfl_recover import api,download,sha,P,E
from fco_restore import extract
from pathlib import Path
import json,os,shutil,re,tempfile
AD=(16371936525,"c92dfe9ae8165ee2299354183b1d8507eaa5a0b7271576f777ae60f101d1fc8e",48470330460,"dc92d1d838723116195e17d139726f4b7af2faa4")
FCO=(16346680419,"23b21eb978121f12822c784b7f500b5500cc1578c1e14f17924929534e698e24",48406470160,"cb1a2b220df554ed54c80eac760dfff68a517c24")
A="a48578979b610595eb307aad7f74ba96712662cbc2aaf2d3054618036f4b394d"
def main():
 req=Path("research/calibri3/runner/AD1_REQUEST.json");r=json.loads(req.read_text())
 assert r["ad1_sha"]==A and r["parent_sha"]==P and r["seed_sha"]==E and r["budget_minutes"]==120 and r["train_only"] and not r["allow_production_promotion"]
 sel=json.loads(Path("research/calibri3/language/risl_day_20261208/ADAPTIVE_01_SELECTION.json").read_text())
 assert sel["selected"]["sha256"]==A and sel["source"]["artifact_id"]==AD[0] and sel["source"]["artifact_sha256"]==AD[1]
 extract(download(*AD),Path("ad1-source"));extract(download(*FCO),Path("ad1-fco-source"))
 source=Path("ad1-source");patch=source/sel["source"]["patch_path"]
 assert sha(patch.read_bytes())==sel["source"]["patch_sha256"] and json.loads(patch.read_text())["trial_sha"]==A
 f=json.loads((source/"FINAL_REPORT.json").read_text());assert f["terminal"] and not f["candidate_accepted"] and f["train_only"]
 o=Path("ad1-state");o.mkdir(exist_ok=True)
 identity=dict(request_sha=sha(req.read_bytes()),head=os.environ["GITHUB_SHA"],run=int(os.environ["GITHUB_RUN_ID"]),ad1=A,parent=P,seed=E,source_sha=AD[1],fco_sha=FCO[1])
 attempt=int(os.environ["GITHUB_RUN_ATTEMPT"])
 if attempt>1:
  items=json.loads(api(f'/actions/runs/{identity["run"]}/artifacts?per_page=100'))["artifacts"];opts=[]
  for a in items:
   m=re.fullmatch(r"ad1-(\d+)-(\d+)",a["name"])
   if m and int(m[1])<attempt and not a["expired"]:opts.append((int(m[1]),int(m[2]),a))
  assert opts
  for _,_,a in sorted(opts,key=lambda x:x[:2],reverse=True):
   with tempfile.TemporaryDirectory() as td:
    try:
     q=Path(td);extract(download(a["id"],a["digest"].removeprefix("sha256:"),identity["run"],identity["head"]),q)
     old=json.loads((q/"IDENTITY.json").read_text());assert all(old[k]==v for k,v in identity.items())
     shutil.copytree(q,o,dirs_exist_ok=True);break
    except (AssertionError,ValueError,KeyError,OSError) as exc:print("AD1_REJECT_CHECKPOINT",str(exc),flush=True)
  else:raise RuntimeError("no valid checkpoint")
 else:
  identity["deadline"]=int(os.environ["AD1_DEADLINE"])
  (o/"IDENTITY.json").write_text(json.dumps(identity,sort_keys=True)+"\n")
 print("AD1_PINNED_SOURCE_OK",A,flush=True)
if __name__=="__main__":main()
