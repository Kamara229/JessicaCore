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
 req=Path("research/calibri3/runner/CFL01_REQUEST.json");r=json.loads(req.read_text())
 assert r["budget_minutes"]==90 and r["source_artifact"]==SOURCE and r["source_sha"]==DIG and r["train_only"] and not r["production_promotion"]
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
 print("CFL_RESTORED",SOURCE,DIG,flush=True)
if __name__=="__main__":main()
