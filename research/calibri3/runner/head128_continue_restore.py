"""Resume the exact wide HEAD experiment; never change the selected CORE."""
import head_width_restore
from sfl_recover import download,sha
from pathlib import Path
import zipfile,io,json
q=json.loads(Path("research/calibri3/runner/HEAD128_CONTINUE_REQUEST.json").read_text())
assert q["budget_minutes"]==240 and q["train_only"] and not q["production_promotion"]
raw=download(16671291063,"9208bb8eb87b7b0be86ed6058344715ebf116f3b51e0b29f419215130b115da0",49092726100,"1c9e76f784329412607780dda1f4aa477c8d7515")
o=Path("direct-state/width_source")
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 r=json.loads(z.read("head_width/REPORT.json"));assert r["matched_steps"]==320 and r["complete_paired_evaluations"]==5
 assert r["bank_sha"]==q["bank"] and r["best"]["128"]["head_sha"]==q["wide_seed"]
 b=z.read("head_width/best128/HEAD");assert sha(b)==q["wide_seed"] and len(b)==262132;(o/"HEAD128").write_bytes(b)
 e=r["epochs"][3]["arms"]["128"];assert r["epochs"][3]["epoch"]==4 and e["generation"]["correct_role_words"]==186
 h=z.read("head_width/epoch_004/128/HEAD");assert sha(h)==e["head_sha"] and len(h)==262132;(o/"HEAD128_exploratory").write_bytes(h)
 (o/"WIDTH_REPORT.json").write_text(json.dumps(r))
assert sha((o/"BANK.c3pk").read_bytes())==q["bank"] and sha((o/"HEAD").read_bytes())==q["narrow_seed"]
print("HEAD128_RESTORED",q["wide_seed"],sha(h),flush=True)
