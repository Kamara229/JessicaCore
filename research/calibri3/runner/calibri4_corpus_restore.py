"""Pin Beta source and stage handoff; old Alpha restore remains immutable."""
import calibri4_beta_restore
from sfl_recover import api,sha
from pathlib import Path,PurePosixPath
import json,os,io,zipfile,stat
q=json.loads(Path("research/calibri3/runner/CALIBRI4_CORPUS_REQUEST.json").read_text())
stage=int(os.environ["C4_CORPUS_STAGE"]);assert stage in (1,2) and q["budget_minutes"]==480 and q["train_only"] and not q["production_promotion"]
o=Path("direct-state/c4c_candidates");o.mkdir()
branch="research/calibri4-global-language-20261215"
def verified(aid,run,head,digest):
 m=json.loads(api(f"/actions/artifacts/{aid}"));w=m["workflow_run"]
 assert not m["expired"] and m["digest"]=="sha256:"+digest
 assert w["id"]==run and w["head_sha"]==head and w["head_branch"]==branch
 raw=api(f"/actions/artifacts/{aid}/zip");assert sha(raw)==digest
 return zipfile.ZipFile(io.BytesIO(raw))
def extract(z,prefix,dst,rec):
 dst.mkdir()
 for n in z.namelist():
  if not n.startswith(prefix):continue
  name=n[len(prefix):]
  if name not in ("HEAD","BANK.c3pk","SELECTION.json","natural_train.json") and not (name.startswith("generation/batch_") and name.endswith(".json") and name.count("/")==1):continue
  p=PurePosixPath(name);assert not p.is_absolute() and ".." not in p.parts and not stat.S_ISLNK(z.getinfo(n).external_attr>>16)
  dest=dst.joinpath(*p.parts);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(z.read(n))
 assert sha((dst/"BANK.c3pk").read_bytes())==rec["bank_sha"] and sha((dst/"HEAD").read_bytes())==rec["head_sha"]
 assert len((dst/"HEAD").read_bytes())==6128212
 assert len(list((dst/"generation").glob("batch_*.json")))==71
 (dst/"SELECTION.json").write_text(json.dumps(rec))
if stage==1:
 with verified(16917298077,49569482904,"592e8d58a7565e36fe9c3e58b156b4e481f3602d","7bbf494dbda5bb4c7a91809ef07602a824495ff5e46a61370eb5decfa377a466") as z:
  r=json.loads(z.read("calibri4_beta/REPORT.json"))
  for name,prefix,rec,pin in (
   ("control","initial",r["initial"],"1e41b625e3050af82bf9163d893248cfd4b50363f96e3228638900e24f8c8282"),
   ("beta1","round_001",r["rounds"][0],"058912ad73f2145b281d1fc12e83bdf34af38f45d1d2e5fea22a58152d8579d0"),
   ("beta2","round_002",r["rounds"][1],"21240d725f6ef8e675ce5f88038b4a8f807165bc09ea711eeebdd4b5a4e9d0a9")):
   assert rec["head_sha"]==pin and rec["bank_sha"]==q["bank"]
   extract(z,"calibri4_beta/"+prefix+"/",o/name,rec)
 # The interrupted run prepared the corpus successfully but did not train.
 # Recover that exact data from the pinned, immutable artifact.
 with verified(16962204880,49719875088,"4fd860d1e58ea63710938f9ad5f029ea8ae14870","6d3870890e07a3c20f5f4fcf574b5e552a186622d6c983b2224a517d1a09044b") as z:
  corpus=z.read("calibri4_corpus/CORPUS.json")
  data=json.loads(corpus)
  assert data["schema"]==1 and data["train_target_tokens"]>=q["corpus_min_unique_target_tokens"]
  (o/"CORPUS.json").write_bytes(corpus)
  print("C4_CORPUS_ARTIFACT_RESTORED",sha(corpus),flush=True)
else:
 run=int(os.environ["GITHUB_RUN_ID"]);items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
 a=[x for x in items if x["name"]=="calibri4-corpus-stage-1" and not x["expired"]];assert len(a)==1
 a=a[0]
 with verified(a["id"],run,os.environ["GITHUB_SHA"],a["digest"].removeprefix("sha256:")) as z:
  r=json.loads(z.read("calibri4_corpus/REPORT.json"));assert r["request_id"]==q["request_id"] and r["stage"]==1
  rec=r["selected"];extract(z,"calibri4_corpus/selected/",o/"resume",rec)
  corpus=z.read("calibri4_corpus/CORPUS.json");assert sha(corpus)==r["corpus_sha"]
  (o/"CORPUS.json").write_bytes(corpus)
  (o/"PREVIOUS.json").write_text(json.dumps(dict(stage1_selected=rec,stage1_rounds=r["rounds"],stage1_training=r["training"],stage1_depth=r.get("depth_comparison",{}))))
print("C4_CORPUS_RESTORED",stage,flush=True)
