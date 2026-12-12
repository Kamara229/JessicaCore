"""Recover original immutable references and the latest accepted physical pair.
Each 4-hour job resumes only the previous verified stage of the same run.
"""
from gfl01_restore import main as original_restore
from sfl_recover import api,download,sha
from pathlib import Path,PurePosixPath
import zipfile,io,json,os,stat
original_restore()
req=json.loads(Path("research/calibri3/runner/PRIMARY_NIGHT_REQUEST.json").read_text())
stage=int(os.environ["PRIMARY_NIGHT_STAGE"]);assert stage in (1,2,3) and int(os.environ["GITHUB_RUN_ATTEMPT"])==1
assert req["total_budget_minutes"]==720 and req["train_only"] and not req["production_promotion"]
if stage==1:
 raw=download(16632576426,req["source_zip_sha256"],48987115362,"27bbdbc6f9e47ed8f1267e75707f09aba47ada70")
 prefix="primary_joint/";source=dict(run=48987115362,artifact=16632576426,sha256=req["source_zip_sha256"])
else:
 run=int(os.environ["GITHUB_RUN_ID"]);commit=os.environ["GITHUB_SHA"]
 items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
 found=[a for a in items if a["name"]==f"calibri-primary-night-stage-{stage-1}" and not a["expired"]];assert len(found)==1
 a=found[0];dig=a["digest"].removeprefix("sha256:");raw=download(a["id"],dig,run,commit)
 prefix="primary_night/";source=dict(run=run,artifact=a["id"],sha256=dig)
out=Path("direct-state/night_source");out.mkdir()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 names=set(z.namelist());assert len(names)==len(z.namelist())
 report=json.loads(z.read(prefix+"REPORT.json"))
 if stage>1:assert report["stage"]==stage-1 and report["request_id"]==req["request_id"]
 for n in z.namelist():
  if not n.startswith(prefix+"selected/"):continue
  name=n[len(prefix+"selected/"):]
  if name not in ("BANK.c3pk","HEAD","SELECTION.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=out.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
r=json.loads((out/"SELECTION.json").read_text())
assert sha((out/"BANK.c3pk").read_bytes())==r["bank_sha"] and sha((out/"HEAD").read_bytes())==r["head_sha"]
assert r["bank_sha"]==report["selected"]["bank_sha"] and r["head_sha"]==report["selected"]["head_sha"]
if stage==1:
 assert r["bank_sha"]==req["bank"] and r["head_sha"]==req["head"] and r["metrics"]["subject"]==74 and r["metrics"]["correct_role_words"]==180 and r["metrics"]["exact"]==16
 origin=r;history=[]
else:
 origin=report["origin"];history=report["previous_stages"]+[dict(stage=stage-1,source=source,rounds=len(report["rounds"]),accepted_count=sum(x["accepted"] for x in report["rounds"]),selected=r,physical_weight_bpp=report["physical_weight_bpp"],status=report["status"])]
 assert origin["bank_sha"]==req["bank"] and origin["head_sha"]==req["head"] and len(history)==stage-1
assert len(list((out/"generation").glob("batch_*.json")))==71
rows=[]
for f in (out/"generation").glob("batch_*.json"):
 q=json.loads(f.read_text());assert q["bank_sha"]==r["bank_sha"] and q["head_sha"]==r["head_sha"];rows+=q["rows"]
assert len(rows)==568 and len({(x["index"],x["mode"]) for x in rows})==568
assert sum(x["exact_tokens"] for x in rows)==r["metrics"]["exact"]
(out/"SOURCE.json").write_text(json.dumps(dict(stage=stage,source=source,origin=origin,previous_stages=history),sort_keys=True)+"\n")
print("NIGHT_JOINT_RESTORED",stage,r["bank_sha"],r["head_sha"],flush=True)
