"""Independent read-only diagnosis. Reuse the verified GFL-01 seed recovery."""
import json,os
from pathlib import Path
from gfl01_restore import main as restore_seed,SEED,BANK,DIG
def main():
 p=Path("research/calibri3/runner/CORE_DIAG01_REQUEST.json")
 r=json.loads(p.read_text())
 assert r["budget_minutes"]==60 and r["seed_head"]==SEED and r["bank_sha"]==BANK and r["source_sha"]==DIG and r["train_only"] and not r["training"] and not r["production_promotion"]
 restore_seed()
if __name__=="__main__":main()
