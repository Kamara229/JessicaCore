#!/usr/bin/env bash
# Immutable inputs already present in this repository's historical Actions artifacts.
set -euo pipefail
export OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
src="$(cd "$(dirname "$0")" && pwd)"
root="${1:?persistent working directory required}"
mkdir -p "$root"
root="$(cd "$root" && pwd)"
cp "$src/tail.py" "$src/replay_worker.py" "$root/"
cp "$src/../language/risl_day_20261208/RISL_E3_PATCH.json" "$root/"
cd "$root"
fetch() {
  local id="$1" file="$2" expected="$3" attempt
  if [[ -f "$file" ]] && echo "$expected  $file" | sha256sum -c -; then return; fi
  for attempt in 1 2 3; do
    rm -f "$file.part"
    if timeout 90s gh api "/repos/${GITHUB_REPOSITORY:?}/actions/artifacts/$id/zip" > "$file.part" &&
       echo "$expected  $file.part" | sha256sum -c -; then
      mv "$file.part" "$file"; return
    fi
    sleep "$((attempt * 2))"
  done
  echo "ERROR: pinned artifact $id unavailable or hash mismatch" >&2
  exit 1
}
fetch 16080209600 portable.zip 620436c407093b9b380348568316d7aed0f12260f0b23f17b00f6ab578180ae0
fetch 16092662249 guard-a1015.zip 82bb4c74580afd6be233afc61d477ad4033a69255e9dc6f5a79d0d01d6341fc7
fetch 16091719155 guard-b54.zip a5943546fa67c00316d9d719bfb80aada9f1469d411c0128dcb21a41812756b8
fetch 16092692867 guard-f54.zip 6e814fdeeadb0619181321003f9e49c7d7949b52f8a71dca67cee01534ecbed7
fetch 16093236790 guard-h54.zip 7a02a141c5db1a7bf524553ca603bcfb72650281fdd74c31c23aa10cc37dc52c
fetch 16092773604 guard-b55.zip 02c89e04ca56b2ae151ce34666aa41af3e0c8fe92144716b16c40e41a2dfbe5f
fetch 16092169029 guard-f55.zip 7574b94e7e5179c111f5d4952b87b70f7a820e2bad689dff405291644114218f
python - <<'PY'
import zipfile,tarfile,io,hashlib,json,subprocess
from pathlib import Path
with zipfile.ZipFile("portable.zip") as z:
 raw=z.read("PORTABLE_F55.tar.gz")
assert hashlib.sha256(raw).hexdigest()=="502636716aea9219bce80393b48db40f68a920ffd649b5365d78cfd639b76e14"
r=Path("portable_f55")
if not r.exists():
 with tarfile.open(fileobj=io.BytesIO(raw)) as t:t.extractall(filter="data")
m=json.loads((r/"manifest.json").read_text())
assert len(m["sha256"])==62 and all(hashlib.sha256((r/p).read_bytes()).hexdigest()==v for p,v in m["sha256"].items())
assert not m["dev_scored"] and not m["exam_accessed"]
subprocess.run(["cc",*m["flags"],"-I",str(r/"src"),*[str(r/"src"/n) for n in m["sources"]],"-lm","-lpcre2-8","-lz","-o","native"],check=True,timeout=240)
print("BOOTSTRAP_OK",hashlib.sha256(Path("native").read_bytes()).hexdigest(),subprocess.check_output(["cc","--version"],text=True).splitlines()[0])
PY
