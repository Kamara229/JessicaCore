from gfl01_restore import main as original_restore
from sfl_recover import api,download,sha
from pathlib import Path
import zipfile,io,json
original_restore()
raw=download(16621228979,"1de7d510872bef3d825ab74f66c81ab477ff52d666f9d5e4c6ee6e4a3256853c",48964569223,"b92a0f150f9b373440f6bbbac86abf791761fe54")
out=Path("direct-state/joint_source");out.mkdir()
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 prefix="primary_words/selected/"
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("BANK.c3pk","HEAD","SELECTION.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=out/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(z.read(n))
assert sha((out/"BANK.c3pk").read_bytes())=="73800644fb1e52bd77e29733660e4f88e075bba1a91439aaed0cf7a963593bdc"
assert sha((out/"HEAD").read_bytes())=="860b312c9ff64a94199355e9d0dd034b89862a7a03b4eccd59181b04f4627421"
r=json.loads((out/"SELECTION.json").read_text());assert r["round"]==23 and r["metrics"]["subject"]==68 and r["metrics"]["exact"]==16
assert len(list((out/"generation").glob("batch_*.json")))==71
print("JOINT_RESTORED",r["bank_sha"],r["head_sha"],flush=True)
