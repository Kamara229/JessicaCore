"""Pure bounded evidence-dependent scheduler policy. No free-form execution."""
import math
def rank_config(config,history,sensitivity):
 group,step,budget=config
 # Bias to measured discrete sensitivity, but diversify after a rejected direction.
 relevant=[h for h in history if h["group"]==group]
 scale=sensitivity[group]
 score=math.log1p(100*scale)+0.4*math.log2(step)+0.1*math.log2(budget/128)
 for h in relevant:
  if h["status"]=="dual_pass":score+=.6 if step<=2*h["step"] else -.4
  elif h["status"] in ("rejected_reserve","rejected_ce"):score-=1.5 if step>=h["step"] else -.15
  elif h["status"] in ("screen_negative","no_candidate","duplicate","infra_blocked"):score-=.65 if step>=h["step"] else .05
  if h.get("screen_gain") is not None:score+=max(-.5,min(.5,h["screen_gain"]*2))
  score-=.2
 return score
def select_config(pool,history,sensitivity):
 done={(h["group"],h["step"],h["budget"]) for h in history}
 options=[(rank_config(c,history,sensitivity),c) for c in pool if c not in done]
 return max(options,key=lambda v:(v[0],v[1])) if options else None
def route_after_screen(gain,first_lost,remaining,guard_estimate):
 if gain<=0 or first_lost>0:return "screen_negative"
 if remaining<guard_estimate+240:return "screen_only_budget"
 return "guard"
def selftest():
 p=[("a",2,128),("a",4,128),("b",2,128)];s={"a":.55,"b":.45}
 a=select_config(p,[],s);assert a[1]==("a",4,128)
 h=[{"group":"a","step":4,"budget":128,"status":"rejected_reserve","screen_gain":.02}]
 assert select_config(p,h,s)[1]!=a[1]
 assert route_after_screen(.02,0,500,1300)=="screen_only_budget"
 assert route_after_screen(.02,1,4000,1300)=="screen_negative"
 assert route_after_screen(.02,0,4000,1300)=="guard"
 assert select_config(p,[dict(group=g,step=t,budget=b,status="no_candidate") for g,t,b in p],s) is None
 print("ADAPTIVE_POLICY_SELFTEST_OK",flush=True)
if __name__=="__main__":selftest()
