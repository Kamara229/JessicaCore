"""Fixed parent-error weighting, no DEV or answer filtering at inference."""
def annotate_errors(batch,errors):
    assert len(batch)==18 and len(errors)==172
    assert all(len(r["g"])==2 for r in batch)
    assert {r["answer"] for r in batch[-2:]}=={"а","м"}
    assert all(r["q"] not in errors for r in batch[-2:])
    rows=[dict(r,replay_weight=8 if i>=16 else (4 if r["q"] in errors else 1))
          for i,r in enumerate(batch)]
    return rows,2*sum(r["replay_weight"] for r in rows)

def self_test():
    errors={str(i) for i in range(172)}
    rows=[{"q":str(i),"answer":"а","g":[1,2]} for i in range(16)]
    rows+= [{"q":"replay-a","answer":"а","g":[1,2]},{"q":"replay-m","answer":"м","g":[3,2]}]
    a,d=annotate_errors(rows,errors)
    assert d==160 and [r["replay_weight"] for r in a]==[4]*16+[8]*2
    assert all("replay_weight" not in r for r in rows)

if __name__=="__main__":self_test()
