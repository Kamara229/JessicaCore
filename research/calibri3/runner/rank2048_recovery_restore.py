"""Restore verified candidate9 or the first stage's selected physical model."""
import wide_night_restore
from sfl_recover import api,download,sha
from pathlib import Path,PurePosixPath
import zipfile,io,json,os,stat
q=json.loads(Path("research/calibri3/runner/RANK2048_RECOVERY_REQUEST.json").read_text())
stage=int(os.environ["RANK2048_RECOVERY_STAGE"]);assert stage in (1,2) and q["budget_minutes"]==480 and q["train_only"] and not q["production_promotion"]
o=Path("direct-state/rank2048_recovery_source");o.mkdir()
if stage==1:
 raw=download(16836324081,"e91059098992bdd356b2cb6c576d7ae8d49f56b0576530fd399ebcfa74ae88e9",49348849173,"b7580750301bd2c3930bb93787a2b285a9e844c9")
 prefix="rank2048/round_013/";source=dict(run=49348849173,artifact=16836324081)
else:
 run=int(os.environ["GITHUB_RUN_ID"]);items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
 a=[x for x in items if x["name"]=="calibri-rank2048-recovery-stage-1" and not x["expired"]];assert len(a)==1
 a=a[0];raw=download(a["id"],a["digest"].removeprefix("sha256:"),run,os.environ["GITHUB_SHA"]);prefix="rank2048_recovery/selected/";source=dict(run=run,artifact=a["id"])
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("HEAD","BANK.c3pk","SELECTION.json","natural_train.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=o.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
 if stage==1:
  r=json.loads(z.read("rank2048/REPORT.json"));x=r["rounds"][12]
  assert x["round"]==13 and x["head_sha"]==q["head"] and x["bank_sha"]==q["bank"] and x["natural"]["exact"]==16
  rec=dict(bank_sha=q["bank"],head_sha=q["head"],metrics=x["metrics"],natural=x["natural"],legacy=x["legacy"],causal=x["causal"],round=0)
  (o/"SELECTION.json").write_text(json.dumps(rec));origin=rec;history=[]
 else:
  r=json.loads(z.read("rank2048_recovery/REPORT.json"));assert r["stage"]==1 and r["request_id"]==q["request_id"]
  rec=json.loads((o/"SELECTION.json").read_text());assert rec["bank_sha"]==r["selected"]["bank_sha"] and rec["head_sha"]==r["selected"]["head_sha"]
  origin=r["origin"];history=[dict(stage=1,source=source,rounds=len(r["rounds"]),selected=rec,status=r["status"])]
assert origin["bank_sha"]==q["bank"] and origin["head_sha"]==q["head"]
assert sha((o/"BANK.c3pk").read_bytes())==rec["bank_sha"] and sha((o/"HEAD").read_bytes())==rec["head_sha"]
assert len((o/"HEAD").read_bytes())==4794452
assert len(list((o/"generation").glob("batch_*.json")))==71
rows=[]
for f in (o/"generation").glob("batch_*.json"):
 v=json.loads(f.read_text());assert v["bank_sha"]==rec["bank_sha"] and v["head_sha"]==rec["head_sha"];rows+=v["rows"]
assert len(rows)==568 and len({(x["index"],x["mode"]) for x in rows})==568
assert sum(x["exact_tokens"] for x in json.loads((o/"natural_train.json").read_text()))==rec["natural"]["exact"]
(o/"SOURCE.json").write_text(json.dumps(dict(stage=stage,source=source,origin=origin,history=history)))
print("RANK2048_RESTORED",stage,rec["bank_sha"],rec["head_sha"],flush=True)
