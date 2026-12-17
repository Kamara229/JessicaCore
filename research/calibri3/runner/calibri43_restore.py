"""Restore the verified end-of-night Calibri 4.2 physical checkpoint."""
import json
from calibri4_corpus_restore import verified,extract,o
with verified(17076000827,49904937138,"be7d06995d559b8b94d06d878b5b89bc2d13a759","15003f8252e60ca7978969a868793d3e178f74136d9c3cd70aa09e50eb5b0ddc") as z:
 r=json.loads(z.read("calibri4_corpus/REPORT.json"));assert r["status"]=="complete" and r["stage"]==2
 rec=r["selected"]
 assert rec["bank_sha"]=="5abd35f34fd366f0dcd2778a47af99e60bf0acde09c7e75ca1b73c53a1dca2d1"
 assert rec["head_sha"]=="e6ad44352b93ab5664b5aba6ea477e7416bae9c2f920c424e2d36ce5be702a04"
 extract(z,"calibri4_corpus/selected/",o/"arch_source",rec)
 corpus=z.read("calibri4_corpus/CORPUS.json")
 from sfl_recover import sha
 assert sha(corpus)==r["corpus_sha"]
 (o/"CORPUS.json").write_bytes(corpus)
print("C43_SOURCE_RESTORED",rec["bank_sha"],rec["head_sha"],flush=True)
