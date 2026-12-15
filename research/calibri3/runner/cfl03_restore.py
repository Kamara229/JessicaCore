"""CFL-01: pin the final night archive, recover only useful certified inputs."""
from head_night_restore import extract,check
from sfl_recover import api,sha,P,E
from pathlib import Path
import json,os,shutil,tempfile,subprocess,time
SOURCE=16487308655
DIG="66a16c730320139a9d0b53f729c79d8888be7e57687cdf5478d980505838c377"
RUN=48647005433
HEAD="f953cd742b59d017d2e493c477453087596d0289"
PIN=["5183d82d30f94f271516fd405a502fa25106296c48ae00b7a7181ae05718a91f","eb99dbfd5178066bdd1330c5e537da6277a0773a92ba4b5d347e62e866bcc303","804caedfe43af29cf0e5b482619f73dc42556c938f2227c14cba2622afac0d29","ef2a9940eab8dcc49dcf49e0c6c3abb4dba4c4399b4ad859d533782e8c3679be","43fe486e4195a1954fb82885a33dad4f7795dbaae8fc216f3f7d3c9a151abd18"]
def main():
 req=Path("research/calibri3/runner/CFL03_REQUEST.json");r=json.loads(req.read_text())
 assert r["budget_minutes"]==240 and r["source_artifact"]==SOURCE and r["source_sha"]==DIG and r["train_only"] and not r["production_promotion"]
 assert int(os.environ["GITHUB_RUN_ATTEMPT"])==1,"Do not renew the time budget with a rerun"
 m=json.loads(api(f"/actions/runs/{RUN}"));assert m["head_sha"]==HEAD and m["status"]=="completed" and m["conclusion"]=="success"
 m=json.loads(api(f"/actions/artifacts/{SOURCE}"));assert not m["expired"] and m["digest"]=="sha256:"+DIG and m["workflow_run"]["id"]==RUN and m["workflow_run"]["head_sha"]==HEAD
 with tempfile.TemporaryDirectory() as td:
  src=Path(td)/"source";raw=None
  for i in range(2):
   try:
    raw=subprocess.check_output(["gh","api","/repos/"+os.environ["GITHUB_REPOSITORY"]+f"/actions/artifacts/{SOURCE}/zip"],timeout=150);assert sha(raw)==DIG;break
   except (subprocess.SubprocessError,AssertionError):
    if i:raise
  extract(raw,src);del raw;check(src)
  report=json.loads((src/"NIGHT_REPORT.json").read_text());assert report["parent"]=="AD4" and report["night_selected"] is None and report["train_only"]
  o=Path("direct-state");o.mkdir()
  for name in ("AD4","AD5","AD4_generation","AD5_generation","cache"):
   shutil.copytree(src/name,o/name)
  for name in ("IDENTITY.json","PREPARED.json","EXPANDED_HEAD"):
   shutil.copy2(src/name,o/name)
  for t in PIN:
   p=src/"candidates"/t
   assert sha((p/"HEAD").read_bytes())==t and json.loads((p/"PROPOSAL.json").read_text())["bank"]=="AD4"
   q=o/"source_heads"/t;q.mkdir(parents=True)
   for n in ("HEAD","PROPOSAL.json"):shutil.copy2(p/n,q/n)
  identity=json.loads((o/"IDENTITY.json").read_text());identity["deadline"]=int(os.environ["DIRECT_DEADLINE"])
  (o/"IDENTITY.json").write_text(json.dumps(identity,sort_keys=True)+"\n")
  (o/"CFL_IDENTITY.json").write_text(json.dumps(dict(source_run=RUN,source_artifact=SOURCE,source_sha=DIG,head=os.environ["GITHUB_SHA"],request_sha=sha(req.read_bytes()),ad4=identity["ad4"],parent=P,seed=E,deadline=identity["deadline"],pins=PIN),sort_keys=True)+"\n")
 # Exact completed CFL-01 archive, including unfinished CFL-3 ledgers.
 from sfl_recover import download
 cflsrc=16500513896;cfldig="2faf82d96bd4c221ff536d98cf98973ced27d4ccc2ce2d97361b6425e359564c"
 assert r["cfl01_artifact"]==cflsrc and r["cfl01_sha"]==cfldig
 prev=json.loads(api("/actions/runs/48736098161"));assert prev["status"]=="completed" and prev["conclusion"]=="success"
 with tempfile.TemporaryDirectory() as td:
  s=Path(td)/"cfl01";extract(download(cflsrc,cfldig,48736098161,"f8fdffa354b953b47b71eec24e52ad6a83b100b4"),s)
  prev=json.loads((s/"CFL_IDENTITY.json").read_text());assert prev["ad4"]==identity["ad4"] and prev["source_sha"]==DIG and prev["parent"]==P and prev["seed"]==E
  rr=json.loads((s/"cfl/FINAL_REPORT.json").read_text());assert rr["train_only"] and not rr["accepted_research"] and rr["selected"]["proposal"]["sha"]=="4ef20bb0e058d0143865ee2e228516cca8c6bd3ab5ec20c169c4fbe8fcc584c7"
  for q in rr["candidates"]:
   v=q["proposal"];p=s/"cfl/candidates"/v["sha"];assert sha((p/"HEAD").read_bytes())==v["sha"] and v["bank_sha"]==identity["ad4"]
  a=[q for q in rr["candidates"] if q["proposal"]["sha"]=="6bb55fdaa81adceb8ef843dc1da896a389e36da063c895d94c760a8f06f18633"];assert len(a)==1 and a[0]["native_legacy"]["full"] and a[0]["native_school"]["rows"]==572
  shutil.copytree(s/"cfl",o/"cfl")
  (o/"CFL02_SOURCE.json").write_text(json.dumps(dict(cfl01_artifact=cflsrc,cfl01_sha=cfldig,selected=rr["selected"]["proposal"]["sha"],pending=a[0]["proposal"]["sha"],deadline=identity["deadline"]),sort_keys=True)+"\n")
 # Restore the completed CFL-02 source and partial CFL-10, without restarting its work.
 import zipfile,io,stat
 from pathlib import PurePosixPath
 aid=16529131434;dig="ee47ed9595c30a1141c2c26775c7ccee7c61a9bf4e4a93a48fd03ddf15108b00";run=48760979184;head="b28bd87e94dca465d21562f6f82d0a560b964747"
 assert r["cfl02_artifact"]==aid and r["cfl02_sha"]==dig
 meta=json.loads(api(f"/actions/runs/{run}"));assert meta["head_sha"]==head and meta["status"]=="completed" and meta["conclusion"]=="success"
 with tempfile.TemporaryDirectory() as td:
  s=Path(td)/"cfl02";s.mkdir()
  raw=download(aid,dig,run,head)
  with zipfile.ZipFile(io.BytesIO(raw)) as z:
   assert len(z.infolist())<10000 and sum(i.file_size for i in z.infolist())<300000000
   seen=set()
   for i in z.infolist():
    p=PurePosixPath(i.filename)
    assert not p.is_absolute() and ".." not in p.parts and "\\" not in i.filename and not stat.S_ISLNK(i.external_attr>>16)
    if i.is_dir() or p.suffix==".tmp":continue
    assert (p.suffix==".json" or p.name in ("HEAD","BANK.c3pk")) and p not in seen
    seen.add(p);q=s.joinpath(*p.parts);q.parent.mkdir(parents=True,exist_ok=True);b=z.read(i)
    if p.suffix==".json":json.loads(b)
    q.write_bytes(b)
  rr=json.loads((s/"cfl/FINAL_REPORT.json").read_text())
  selected="bca740f47f708860ca683be9c91b7e733103f3efeea2ba56fe09a91fd4c40396"
  pending="445d69cba1bcf0c314e5c9be74e2f863659d34cb8bf114a3f1044bce36a0a7a1"
  assert rr["train_only"] and not rr["accepted_research"] and rr["selected"]["proposal"]["sha"]==selected and rr["selected"]["native_guard_pass"] and rr["selected"]["generation"]["full"]
  a=[q for q in rr["candidates"] if q["proposal"]["sha"]==pending];assert len(a)==1 and a[0]["native_legacy"]["rows"]==433 and a[0]["proposal"]["parent_head"]==selected
  for q in rr["candidates"]:
   v=q["proposal"];p=s/"cfl/candidates"/v["sha"];assert sha((p/"HEAD").read_bytes())==v["sha"] and v["bank_sha"]==identity["ad4"]
  for q in rr["joint"]["candidates"]:
   v=q["proposal"];p=s/"cfl/joint"/v["bank_sha"]
   assert sha((p/"BANK.c3pk").read_bytes())==v["bank_sha"] and sha((p/"HEAD").read_bytes())==v["head_sha"]
  # Old joint branch remains preserved in immutable source. Do not copy its rejected banks into new branch.
  shutil.rmtree(s/"cfl/joint")
  shutil.rmtree(o/"cfl");shutil.copytree(s/"cfl",o/"cfl")
  (o/"CFL03_SOURCE.json").write_text(json.dumps(dict(cfl02_artifact=aid,cfl02_sha=dig,selected=selected,pending=pending,deadline=identity["deadline"],old_joint=rr["joint"],request_sha=sha(req.read_bytes())),sort_keys=True)+"\n")
 print("CFL03_RESTORED",aid,dig,selected,pending,flush=True)
if __name__=="__main__":main()
