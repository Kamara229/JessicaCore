from k3code_tasks import TASKS,evaluate
assert len(TASKS)==12 and len({t["id"] for t in TASKS})==12
for i,src in [(6,'def solve(xs): return sum(x for x in xs if x>0 and x%2==0)'),(7,'def solve(s): return s.lower()==s.lower()[::-1]'),(8,'def solve(xs): return list(dict.fromkeys(xs))'),(9,'def solve(xs): return sum(x>10 for x in xs)'),(10,'def solve(xs): return min(xs)'),(11,'def solve(xs,t): return xs.index(t) if t in xs else -1')]:
    assert evaluate(TASKS[i],src)["correct"]
assert not evaluate(TASKS[6],"def solve(xs):\n import os\n return 0")["correct"]
assert not evaluate(TASKS[6],"def solve(xs):\n return ().__class__")["correct"]
print("coding diagnostic evaluator tests passed")
