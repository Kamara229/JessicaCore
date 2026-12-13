"""Restore exact latest accepted rank128 physical pair and immutable references."""
import head_width_restore
from sfl_recover import download,sha
from pathlib import Path,PurePosixPath
import zipfile,io,json,stat
q=json.loads(Path("research/calibri3/runner/HEAD128_JOINT_REQUEST.json").read_text())
assert q["budget_minutes"]==120 and q["train_only"] and not q["production_promotion"]
raw=download(16682280587,"4239c9ab851913bb502667432cf697308539f44301647d7df154afe456d7b237",49104880558,"9ebeb1edafa2c509245d725a56400c55e1b56ffa")
o=Path("direct-state/wide_joint_source");o.mkdir()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 r=json.loads(z.read("head128_continue/REPORT.json"));assert r["status"]=="complete" and r["accepted_count"]==1
 prefix="head128_continue/selected/"
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("HEAD","SELECTION.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=o.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
 # The frozen bank was exported at the top level, not inside selected.
 (o/"BANK.c3pk").write_bytes(z.read("head128_continue/BANK.c3pk"))
s=json.loads((o/"SELECTION.json").read_text())
assert sha((o/"HEAD").read_bytes())==q["head"]==s["head_sha"]==r["selected"]["head_sha"]
assert sha((o/"BANK.c3pk").read_bytes())==q["bank"]==s["bank_sha"] and len((o/"HEAD").read_bytes())==262132
assert s["round"]==13 and s["metrics"]["correct_role_words"]==186 and s["metrics"]["exact"]==16
assert len(list((o/"generation").glob("batch_*.json")))==71
print("WIDE_JOINT_RESTORED",s["bank_sha"],s["head_sha"],flush=True)
