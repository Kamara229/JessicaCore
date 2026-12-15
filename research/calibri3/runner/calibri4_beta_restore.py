"""Restore exact C4 round003 from the pinned first-stage artifact; validate branch and physical digests."""
import wide_night_restore
from sfl_recover import api,download,sha
from pathlib import Path,PurePosixPath
import zipfile,io,json,os,stat
q=json.loads(Path("research/calibri3/runner/CALIBRI4_BETA_REQUEST.json").read_text())
stage=int(os.environ["CALIBRI4_STAGE"]);assert stage in (1,2) and q["budget_minutes"]==300 and q["train_only"] and not q["production_promotion"]
o=Path("direct-state/calibri4_source");o.mkdir()
assert stage==1
aid=16858524852;run=49465561390;head="6715d29e113a05df6ff4d575b4810df35fd57917"
digest="52142d7cedcf61afa66610dbbdaccb896622d68cff55c7087eea8ab90e72a248"
meta=json.loads(api(f"/actions/artifacts/{aid}"));w=meta["workflow_run"]
assert not meta["expired"] and meta["digest"]=="sha256:"+digest
assert w["id"]==run and w["head_sha"]==head and w["head_branch"]=="research/calibri4-global-language-20261215"
raw=api(f"/actions/artifacts/{aid}/zip");assert sha(raw)==digest
prefix="calibri4_global/round_003/";source=dict(run=run,artifact=aid,round=3)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("HEAD","BANK.c3pk","SELECTION.json","natural_train.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=o.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
 r=json.loads(z.read("calibri4_global/REPORT.json"));x=r["rounds"][2]
 assert x["round"]==3 and x["head_sha"]==q["head"] and x["bank_sha"]==q["bank"]
 assert x["extended"]["exact"]==3 and x["natural"]["exact"]==9 and x["metrics"]["correct_role_words"]==329
 rec=dict(bank_sha=q["bank"],head_sha=q["head"],metrics=x["metrics"],natural=x["natural"],augmented=x["augmented"],extended=x["extended"],legacy=x["legacy"],causal=x["causal"],round=0)
 (o/"SELECTION.json").write_text(json.dumps(rec));origin=rec;history=[]
assert origin["bank_sha"]==q["bank"] and origin["head_sha"]==q["head"]
assert sha((o/"BANK.c3pk").read_bytes())==rec["bank_sha"] and sha((o/"HEAD").read_bytes())==rec["head_sha"]
assert len((o/"HEAD").read_bytes())==6105172
assert len(list((o/"generation").glob("batch_*.json")))==71
rows=[]
for f in (o/"generation").glob("batch_*.json"):
 v=json.loads(f.read_text());assert v["bank_sha"]==rec["bank_sha"] and v["head_sha"]==rec["head_sha"];rows+=v["rows"]
assert len(rows)==568 and len({(x["index"],x["mode"]) for x in rows})==568
assert sum(x["exact_tokens"] for x in json.loads((o/"natural_train.json").read_text()))==rec["natural"]["exact"]
(o/"SOURCE.json").write_text(json.dumps(dict(stage=stage,source=source,origin=origin,history=history)))
print("C4_C3_RESTORED",stage,rec["bank_sha"],rec["head_sha"],flush=True)
