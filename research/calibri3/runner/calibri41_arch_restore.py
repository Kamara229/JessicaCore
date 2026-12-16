"""Restore exact accepted C4 checkpoint without changing the historical pipeline."""
import json
from pathlib import Path
from calibri4_corpus_restore import verified, extract, o
with verified(17028520083,49767853844,"ec1e633de291f8f2e6c0e7d44ffc7aed5dea8678","37c2ca37a99affa63dd86f0b3b29cd1edf5b23de43d472c233c7baf055d287cc") as z:
    r=json.loads(z.read("calibri4_corpus/REPORT.json"))
    assert r["stage"]==2 and r["status"]=="complete"
    rec=r["selected"]
    assert rec["bank_sha"]=="5abd35f34fd366f0dcd2778a47af99e60bf0acde09c7e75ca1b73c53a1dca2d1"
    assert rec["head_sha"]=="e6ad44352b93ab5664b5aba6ea477e7416bae9c2f920c424e2d36ce5be702a04"
    extract(z,"calibri4_corpus/selected/",o/"arch_source",rec)
    (o/"ARCH_SOURCE_REPORT.json").write_text(json.dumps(r))
assert (Path("direct-state/c4c_candidates")/"arch_source"/"HEAD").is_file()
print("C41_SOURCE_RESTORED",rec["bank_sha"],rec["head_sha"],flush=True)
