"""Small pure functions shared by scheduler and its regression tests."""
def next_guard_unit(legacy,school,legacy_done,school_done,legacy_limit,school_limit):
 # Regression: names are strings, indices are integers. Never index a tuple by a name.
 for k,(name,n,g,done,limit) in enumerate((("legacy",18,legacy,legacy_done,legacy_limit),("school",54,school,school_done,school_limit))):
  status=g.get("status","")
  if status.startswith("rejected"):return ("rejected",name,status)
  if status=="pass":
   if not g["full"] or g["trial_ce"]>limit:return ("rejected",name,"incumbent_ce")
   continue
  missing=[i for i in range(n) if i not in done]
  return ("guard",k,missing[0] if missing else n-1)
 return ("qualified",)
def conservative_language_gate(parent,candidate):
 assert set(parent)==set(candidate)
 lost_first=lost_exact=lost_utf8=extra_special=changed=unreviewed=0
 for k,a in parent.items():
  b=candidate[k]
  lost_first+=bool(a["first_correct"] and not b["first_correct"])
  lost_exact+=bool(a["exact_tokens"] and not b["exact_tokens"])
  lost_utf8+=bool(a["utf8_strict"] and not b["utf8_strict"])
  extra_special+=bool(b["unexpected_special"]>a["unexpected_special"])
  if a["tokens"]!=b["tokens"]:
   changed+=1
   # Only unchanged responses or exact corrected reference answers are auto-cleared.
   # All other changed answers require independent language review.
   unreviewed+=not(b["exact_tokens"] and b["utf8_strict"] and b["unexpected_special"]==0)
 return dict(lost_first=lost_first,lost_exact=lost_exact,lost_utf8=lost_utf8,extra_special=extra_special,changed=changed,unreviewed=unreviewed,hard_pass=not(lost_first or lost_exact or lost_utf8 or extra_special),auto_semantic_clear=not unreviewed)
def selftest():
 p={"status":"pass","full":True,"trial_ce":.5}
 assert next_guard_unit({}, {},set(),set(),1,1)==("guard",0,0)
 assert next_guard_unit(p,{},set(range(18)),{0},1,1)==("guard",1,1)
 assert next_guard_unit(p,{},set(),set(),.49,1)==("rejected","legacy","incumbent_ce")
 assert next_guard_unit(p,p,set(),set(),1,1)==("qualified",)
 a=dict(first_correct=False,exact_tokens=False,utf8_strict=True,unexpected_special=0,tokens=[1])
 b={**a,"tokens":[2]};c={**b,"exact_tokens":True,"first_correct":True}
 assert conservative_language_gate({0:a},{0:a})["auto_semantic_clear"]
 assert not conservative_language_gate({0:a},{0:b})["auto_semantic_clear"]
 assert conservative_language_gate({0:a},{0:c})["auto_semantic_clear"]
 assert not conservative_language_gate({0:c},{0:a})["hard_pass"]
 print("SEQ_POLICY_SELFTEST_OK",flush=True)
if __name__=="__main__":selftest()
