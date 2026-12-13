"""Resume the functionally reproduced round8 without rerunning training."""
import head128_joint_restore
from sfl_recover import download,sha
from pathlib import Path,PurePosixPath
import zipfile,io,json,stat
q=json.loads(Path("research/calibri3/runner/ROUND8_CALIBRATE_REQUEST.json").read_text())
assert q["budget_minutes"]==120 and q["train_only"] and not q["production_promotion"]
raw=download(16690141898,"b6b34f8dbf8d8c5713a1cd372225a181e082c142c89deecdc7cfb7f4aa9df4e8",49145689036,"f200ee0d045419d211fa71e72aa6d9d4affca4cb")
o=Path("direct-state/round8_saved");o.mkdir()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 r=json.loads(z.read("round8_repair/REPORT.json"))
 assert r["status"]=="reproduction_mismatch" and not r["reproduction"]["exact_hash_match"]
 assert r["reproduction"]["metrics"]==q["expected_metrics"]
 prefix="round8_repair/candidate8/"
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("HEAD","BANK.c3pk","SELECTION.json","ERRORS.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=o.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
s=json.loads((o/"SELECTION.json").read_text())
assert sha((o/"HEAD").read_bytes())==q["expected_head"]==s["head_sha"]==r["reproduction"]["head_sha"]
assert sha((o/"BANK.c3pk").read_bytes())==q["expected_bank"]==s["bank_sha"]==r["reproduction"]["bank_sha"]
assert len((o/"HEAD").read_bytes())==262132 and s["metrics"]==q["expected_metrics"]
assert len(list((o/"generation").glob("batch_*.json")))==71
for p in (o/"generation").glob("batch_*.json"):
 j=json.loads(p.read_text());assert j["bank_sha"]==s["bank_sha"] and j["head_sha"]==s["head_sha"]
print("ROUND8_SAVED_RESTORED",s["bank_sha"],s["head_sha"],flush=True)
