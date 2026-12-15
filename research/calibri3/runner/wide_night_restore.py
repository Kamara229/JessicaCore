"""Two sequential four-hour stages, always restore one verified selected pair."""
import head128_joint_restore
from sfl_recover import api,download,sha
from pathlib import Path,PurePosixPath
import zipfile,io,json,os,stat
q=json.loads(Path("research/calibri3/runner/WIDE_NIGHT_REQUEST.json").read_text())
stage=int(os.environ["WIDE_NIGHT_STAGE"]);assert stage in (1,2) and q["budget_minutes"]==480 and q["train_only"] and not q["production_promotion"]
o=Path("direct-state/wide_night_source");o.mkdir()
if stage==1:
 raw=download(16695222958,"ab4ac936e8b88de60e921a04b5eabfb6d2608745f06f55324b84e9c5af207cd7",49148945915,"d92050e885817d66fb26e8ca841ebd2b2f1d3d57")
 prefix="round8_calibrate/repair_001/";source=dict(run=49148945915,artifact=16695222958)
else:
 run=int(os.environ["GITHUB_RUN_ID"]);items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
 a=[x for x in items if x["name"]=="calibri-wide-night-stage-1" and not x["expired"]];assert len(a)==1
 a=a[0];raw=download(a["id"],a["digest"].removeprefix("sha256:"),run,os.environ["GITHUB_SHA"]);prefix="wide_night/selected/";source=dict(run=run,artifact=a["id"])
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("HEAD","BANK.c3pk","SELECTION.json","natural_train.json","natural_holdout.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=o.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
 if stage==1:
  (o/"BANK.c3pk").write_bytes(z.read("round8_calibrate/candidate8/BANK.c3pk"))
  r=json.loads(z.read("round8_calibrate/REPORT.json"));x=r["rounds"][0]
  assert x["round"]==1 and x["head_sha"]==q["head"] and x["generation"]["correct_role_words"]==187
  rec=dict(bank_sha=q["bank"],head_sha=q["head"],metrics=x["generation"],round=0)
  (o/"SELECTION.json").write_text(json.dumps(rec));origin=rec;history=[]
 else:
  r=json.loads(z.read("wide_night/REPORT.json"));assert r["stage"]==1 and r["request_id"]==q["request_id"]
  rec=json.loads((o/"SELECTION.json").read_text());assert rec["bank_sha"]==r["selected"]["bank_sha"] and rec["head_sha"]==r["selected"]["head_sha"]
  origin=r["origin"];history=[dict(stage=1,source=source,rounds=len(r["rounds"]),accepted_count=sum(x["accepted"] for x in r["rounds"]),selected=rec,status=r["status"])]
assert origin["bank_sha"]==q["bank"] and origin["head_sha"]==q["head"]
assert sha((o/"BANK.c3pk").read_bytes())==rec["bank_sha"] and sha((o/"HEAD").read_bytes())==rec["head_sha"] and len((o/"HEAD").read_bytes())==262132
assert len(list((o/"generation").glob("batch_*.json")))==71
rows=[]
for f in (o/"generation").glob("batch_*.json"):
 v=json.loads(f.read_text());assert v["bank_sha"]==rec["bank_sha"] and v["head_sha"]==rec["head_sha"];rows+=v["rows"]
assert len(rows)==568 and len({(x["index"],x["mode"]) for x in rows})==568
(o/"SOURCE.json").write_text(json.dumps(dict(stage=stage,source=source,origin=origin,history=history)))
print("WIDE_NIGHT_RESTORED",stage,rec["bank_sha"],rec["head_sha"],flush=True)
