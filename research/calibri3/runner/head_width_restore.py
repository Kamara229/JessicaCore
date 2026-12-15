from gfl01_restore import main as original_restore
from sfl_recover import api,download,sha
from pathlib import Path,PurePosixPath
import zipfile,io,json,stat
original_restore()
r=json.loads(Path("research/calibri3/runner/HEAD_WIDTH_REQUEST.json").read_text())
assert r["budget_minutes"]==120 and r["train_only"] and not r["production_promotion"]
raw=download(16664026074,"0f9b9477a8f48099fb4d09d2d1d6e02da1d60c3dd9d99fd1773f1f96c3bcb2dc",49022149081,"5a3d4f94517cb76054704004b687849bcc33270e")
o=Path("direct-state/width_source");o.mkdir()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 prefix="primary_night/selected/"
 report=json.loads(z.read("primary_night/REPORT.json"));assert report["stage"]==3
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("HEAD","BANK.c3pk","SELECTION.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=o.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
s=json.loads((o/"SELECTION.json").read_text())
assert sha((o/"HEAD").read_bytes())==r["head"]==s["head_sha"]==report["selected"]["head_sha"]
assert sha((o/"BANK.c3pk").read_bytes())==r["bank"]==s["bank_sha"]==report["selected"]["bank_sha"]
assert s["metrics"]["correct_role_words"]==185 and s["metrics"]["exact"]==16
assert len(list((o/"generation").glob("batch_*.json")))==71
print("WIDTH_RESTORED",s["bank_sha"],s["head_sha"],flush=True)
