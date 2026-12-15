"""Recover exact SFL repair artifacts and checkpoint a bounded research run."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import time
import zipfile

SOURCE_RUN=48360874063
SOURCE_SHA="bbaaacef1e5cc9c1d16d4fa5caa6dfd169657f04"
BRANCH="research/calibri3-language-baseline-20261129"
P="efd4ab9c67d339fce5b7d1957dcecb0492dbeaf8b0d3049ac9ed9554662bdbdd"
E="fb5286431b017715997e640268d461cb4810757a5bea4cdd5eb1080458c4c759"
OBJECTIVES="6c208f1a4839e728623f24e9c531c06955027beeaab499a4fb03de13f38a434c"
PINS={
 "proposals":(16313505865,"208f1122c3d12033d840659048e67abe1c7c7c10b8df87e6fec0c4dee4cbe5f0"),
 "guards":(16313258651,"7c8e1e4c7661de63ed869415f780f18b1be01d36d6b53b7c867303a1a317e054"),
}
def sha(b):return hashlib.sha256(b).hexdigest()
def api(path):
 for attempt in range(3):
  try:return subprocess.check_output(["gh","api","/repos/"+os.environ["GITHUB_REPOSITORY"]+path],timeout=90)
  except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
   if attempt==2:raise
   time.sleep(2**attempt)
def download(aid,digest,run,head):
 meta=json.loads(api(f"/actions/artifacts/{aid}"))
 w=meta["workflow_run"]
 assert not meta["expired"] and meta["digest"]=="sha256:"+digest
 assert w["id"]==run and w["head_sha"]==head and w["head_branch"]==BRANCH
 raw=api(f"/actions/artifacts/{aid}/zip")
 assert sha(raw)==digest,"artifact ZIP digest mismatch"
 return raw
def safe_extract(raw,dest):
 dest.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  seen=set()
  assert len(z.infolist())<10000 and sum(i.file_size for i in z.infolist())<100_000_000
  for i in z.infolist():
   p=PurePosixPath(i.filename)
   assert not p.is_absolute() and ".." not in p.parts and "\\" not in i.filename
   assert not stat.S_ISLNK(i.external_attr>>16)
   if i.is_dir():continue
   if p.suffix==".tmp":continue # incomplete atomic writes are never checkpoints
   assert p.suffix==".json" and p not in seen
   seen.add(p)
   target=dest.joinpath(*p.parts);target.parent.mkdir(parents=True,exist_ok=True)
   data=z.read(i);json.loads(data);target.write_bytes(data)
def restore(dest):
 request=json.loads(Path("research/calibri3/runner/SFL_REPAIR_REQUEST.json").read_text())
 assert request["schema"]==1 and request["phase"]=="sfl01_repair" and request["mode"]=="resume_attestation"
 assert request["seed_sha"]==E and request["objectives_artifact_id"]==16273550958 and request["objectives_sha256"]==OBJECTIVES
 assert request["job_budget_minutes"]==118 and request["allow_public_research_artifacts"] is True and request["allow_promotion"] is False
 assert request["source_run_id"]==SOURCE_RUN
 for key,(aid,digest) in PINS.items():
  safe_extract(download(aid,digest,SOURCE_RUN,SOURCE_SHA),dest/key)
  print("RESTORED_PIN",key,aid,digest,flush=True)
 run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"])
 if attempt>1:
  items=json.loads(api(f"/actions/runs/{run}/artifacts?per_page=100"))["artifacts"]
  options=[]
  for a in items:
   m=re.fullmatch(r"sfl-resume-(\d+)-(\d+)",a["name"])
   if m and int(m[1])<attempt and not a["expired"]:
    options.append((int(m[1]),int(m[2]),a))
  if options:
   a=max(options,key=lambda x:x[:2])[2]
   with __import__('tempfile').TemporaryDirectory() as td:
    recovered=Path(td)
    safe_extract(download(a["id"],a["digest"].removeprefix("sha256:"),run,os.environ["GITHUB_SHA"]),recovered)
    for p in (dest/"proposals").rglob("*.json"):
     assert (recovered/p.relative_to(dest)).read_bytes()==p.read_bytes(),"checkpoint proposals differ from pinned proposals"
    for group in ("guards","generation"):
     if (recovered/group).is_dir():
      __import__('shutil').copytree(recovered/group,dest/group,dirs_exist_ok=True)
   print("RESTORED_ATTEMPT_CHECKPOINT",a["name"],a["id"],flush=True)
 r=json.loads((dest/"proposals/RESUME_REPORT.json").read_text())
 assert r["objectives_artifact"]==16273550958 and r["objectives_sha"]==OBJECTIVES and r["seed_sha"]==E and r["parent_sha"]==P
 assert r["gradient_recomputed"] is False and r["architecture_changed"] is False and r["candidate_accepted"] is False
 assert sorted(p.name for p in (dest/"proposals").glob("trial_*"))==["trial_128","trial_256","trial_768"]
 for budget in (128,256,768):
  d=dest/"proposals"/f"trial_{budget}"
  p=json.loads((d/"PROPOSAL.json").read_text())
  assert p["status"]=="candidate_exported" and p["budget"]==budget and not p["candidate_accepted"]
  assert p["objectives_archive_sha"]==OBJECTIVES and sha((d/"PATCH.json").read_bytes())==p["patch_sha"]
  patch=json.loads((d/"PATCH.json").read_text())
  assert patch["parent_sha"]==P and patch["seed_sha"]==E and patch["trial_sha"]==p["trial_sha"]
  for group in ("legacy","school"):
   assert (dest/"guards"/d.name/group).is_dir()
 (dest/"generation").mkdir(exist_ok=True)
def guards_terminal(dest):
 for budget in (128,256,768):
  for group in ("legacy","school"):
   p=json.loads((dest/"guards"/f"trial_{budget}"/group/"PROGRESS.json").read_text())
   assert p["status"] in ("pass","rejected_reserve","rejected_ce","skipped_legacy_not_passed")
   assert p["candidate_accepted"] is False
   if p["status"]=="pass":assert p["full"] and p["lost"]==p["reserve_fail"]==0
   if group=="legacy":assert p["status"]!="skipped_legacy_not_passed"
 print("DUAL_GUARDS_TERMINAL",flush=True)
def terminal(dest):
 guards_terminal(dest)
 report=json.loads((dest/"generation/REPORT.json").read_text())
 assert report["status"] in ("completed","no_dual_guard_pass") and report["candidate_accepted"] is False
 print("ATTESTATION_TERMINAL",report["status"],flush=True)
if __name__=="__main__":
 dest=Path(sys.argv[2])
 if sys.argv[1]=="restore":restore(dest)
 elif sys.argv[1]=="guards-terminal":guards_terminal(dest)
 elif sys.argv[1]=="terminal":terminal(dest)
 else:raise ValueError(sys.argv[1])
