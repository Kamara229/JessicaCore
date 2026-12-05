"""Native per-row retention of previously mastered TRAIN prompts."""
def correct_ids(result):
    return {m:{r["id"] for r in rows if r["exact_EOS"]} for m,(rows,_) in result.items()}

def retained(result,required):
    got=correct_ids(result)
    return {m:len(required[m]-got[m]) for m in required}
