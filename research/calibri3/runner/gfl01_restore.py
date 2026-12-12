"""Restore one exact generative HEAD and its matched TRAIN features."""
from sfl_recover import api,download,sha,P,E
from pathlib import Path,PurePosixPath
import json,os,zipfile,io,stat
AID=16487308655
DIG="66a16c730320139a9d0b53f729c79d8888be7e57687cdf5478d980505838c377"
RUN=48647005433
HEAD="f953cd742b59d017d2e493c477453087596d0289"
SEED="ef2a9940eab8dcc49dcf49e0c6c3abb4dba4c4399b4ad859d533782e8c3679be"
BANK="b33e521a630631318453ad1d7600a2b685c2162fb7e453173916701714ac4d59"
def main():
 req=Path("research/calibri3/runner/GFL01_REQUEST.json");r=json.loads(req.read_text())
 assert r["budget_minutes"]==10 and r["seed_head"]==SEED and r["source_sha"]==DIG and r["train_only"] and not r["production_promotion"]
 assert int(os.environ["GITHUB_RUN_ATTEMPT"])==1
 m=json.loads(api(f"/actions/runs/{RUN}"));assert m["head_sha"]==HEAD and m["status"]=="completed" and m["conclusion"]=="success"
 o=Path("direct-state");o.mkdir()
 raw=download(AID,DIG,RUN,HEAD)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  assert len(z.infolist())<10000 and sum(i.file_size for i in z.infolist())<1000000000
  seen=set()
  for i in z.infolist():
   p=PurePosixPath(i.filename)
   assert not p.is_absolute() and ".." not in p.parts and "\\" not in i.filename and not stat.S_ISLNK(i.external_attr>>16)
   if i.is_dir() or p.suffix==".tmp":continue
   n=str(p)
   if not (n in ("IDENTITY.json","PREPARED.json","EXPANDED_HEAD") or n.startswith(("AD4/","AD5/","cache/AD4/","candidates/"+SEED+"/"))):continue
   assert p not in seen;seen.add(p)
   q=o.joinpath(*p.parts);q.parent.mkdir(parents=True,exist_ok=True);b=z.read(i)
   if p.suffix==".json":json.loads(b)
   q.write_bytes(b)
 i=json.loads((o/"IDENTITY.json").read_text());assert i["ad4"]==BANK and i["parent"]==P and i["seed"]==E
 i["deadline"]=int(os.environ["DIRECT_DEADLINE"]);(o/"IDENTITY.json").write_text(json.dumps(i,sort_keys=True)+"\n")
 p=o/"candidates"/SEED
 assert sha((p/"HEAD").read_bytes())==SEED
 q=json.loads((p/"PROPOSAL.json").read_text());assert q["bank_sha"]==BANK and q["epoch"]==20
 rows=[]
 for f in (p/"generation").glob("batch_*.json"):
  b=json.loads(f.read_text());assert b["head_sha"]==SEED and b["bank_sha"]==BANK;rows+=b["rows"]
 assert len({(x["index"],x["mode"]) for x in rows})==len(rows)==568 and sum(x["first_correct"] for x in rows)==304 and sum(x["exact_tokens"] for x in rows)==16
 for f in (o/"cache"/"AD4").rglob("batch_*.json"):
  q=json.loads(f.read_text());assert q["bank"]==BANK and sha(f.with_suffix(".npz").read_bytes())==q["sha"]
 assert len(list((o/"cache"/"AD4").rglob("batch_*.json")))==108
 (o/"GFL_IDENTITY.json").write_text(json.dumps(dict(source_run=RUN,source_artifact=AID,source_sha=DIG,seed_head=SEED,bank=BANK,deadline=i["deadline"],train_only=True,request_sha=sha(req.read_bytes())),sort_keys=True)+"\n")
 print("GFL_RESTORED",SEED,BANK,flush=True)
if __name__=="__main__":main()
