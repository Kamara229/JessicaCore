"""Run locally. Trusted reference functions are never packaged with inference."""
import contextlib
import io
import json
from collections import Counter
from k37tasks import TASKS37, evaluate37

SYN=[
"""def solve(xs):
    best=cur=0
    for i,x in enumerate(xs):
        cur=cur+1 if i and x==xs[i-1] else 1
        best=max(best,cur)
    return best""",
"def solve(s): return next((i for i,x in enumerate(s) if s.count(x)==1),-1)",
"def solve(xs,k):\n    if not xs: return []\n    k%=len(xs)\n    return xs[k:]+xs[:k]",
"def solve(xs): return [sum(xs[:i]) for i in range(1,len(xs)+1)]",
"""def solve(s):
    depth=0
    for c in s:
        depth+=1 if c=='(' else -1
        if depth<0: return False
    return depth==0""",
"def solve(xs): return sorted(set(xs))[-2] if len(set(xs))>1 else None",
"def solve(s,sub): return sum(s.startswith(sub,i) for i in range(len(s)))",
"def solve(xs,t): return any(t-x in xs[:i] for i,x in enumerate(xs))",
"def solve(xs,k): return max(sum(xs[i:i+k]) for i in range(len(xs)-k+1)) if 0<k<=len(xs) else None",
"def solve(s): return ' '.join(s.split()[::-1])",
"def solve(a,b): return [x for x in sorted(set(a)&set(b)) for _ in range(min(a.count(x),b.count(x)))]",
"def solve(xs): return [i for i in range(1,len(xs)-1) if xs[i-1]<xs[i]>xs[i+1]]"]
FIX=[
"def solve(xs,t): return len(xs)-1-xs[::-1].index(t) if t in xs else -1",
"def solve(xs): return [x for x in xs if x%2]",
"def solve(xs): return all(a<=b for a,b in zip(xs,xs[1:]))",
"def solve(s,p): return s.removeprefix(p)",
"def solve(xs,a,b): return sum(a<=x<=b for x in xs)",
"def solve(xs,k): return [xs[i:i+k] for i in range(0,len(xs),k)]",
"def solve(a,b): return -(-a//b)",
"def solve(xs): return [b-a for a,b in zip(xs,xs[1:])]",
"def solve(xs): return {x:xs.count(x) for x in set(xs)}",
"def solve(xs): return next(x for x in range(len(xs)+1) if x not in xs)",
"def solve(xs): return max(xs,key=len,default=None)",
"def solve(a,b): return sorted(a)==sorted(b)"]
COMPOSE=[
"def digits(n):return sum(map(int,str(abs(n))))\ndef solve(xs):return list(map(digits,xs))",
"def clean(s):return s.strip().lower()\ndef solve(xs):return [clean(x) for x in xs if clean(x)]",
"def clamp(x):return min(max(x,0),100)\ndef solve(xs):return sum(clamp(x) for x in xs)",
"def odd(x):return x%2==1\ndef solve(rows):return [sum(odd(x) for x in r) for r in rows]",
"def span(xs):return max(xs)-min(xs)\ndef solve(rows):return max((span(r) for r in rows if r),default=0)",
"def initial(s):return s[0].upper()\ndef solve(s):return ''.join(initial(w) for w in s.split())",
"def square(x):return x*x\ndef solve(xs):return sum(square(x-y) for x,y in zip(xs,xs[1:]))",
"def vowels(s):return sum(c in 'aeiou' for c in s.lower())\ndef solve(xs):return [s for s in xs if vowels(s)>=2]",
"def factor(n):return next(x for x in range(2,n+1) if n%x==0)\ndef solve(xs):return [n for n in xs if n==factor(n)]",
"def pair(a,b):return sorted([a,b])\ndef solve(xs):return [pair(a,b) for a,b in zip(xs[::2],xs[1::2])]",
"def suffix(s):return s.rpartition('.')[-1] if '.' in s else ''\ndef solve(xs):return sorted({suffix(s) for s in xs if suffix(s)})",
"def sign(x):return (x>0)-(x<0)\ndef solve(xs):return sum(sign(x)!=sign(y) for x,y in zip(xs,xs[1:]))"]


def test37():
    assert len({x['id'] for x in TASKS37})==len({x['prompt'] for x in TASKS37})==len(TASKS37)==48
    assert Counter((x["domain"],x["lang"]) for x in TASKS37)=={(d,l):6 for d in ('synthesis','repair','semantics','composition') for l in ('ru','en')}
    refs={'synthesis':SYN,'repair':FIX,'composition':COMPOSE}
    total=0
    tasks=json.loads(json.dumps(TASKS37))
    for t in tasks:
        n=int(t['id'][-2:])-1
        if t['domain'] in refs:
            code=refs[t['domain']][n]
            if t['domain']=='repair':
                buggy=t['prompt'][t['prompt'].index('def solve'):]
                assert not evaluate37(t,buggy)['correct'], t
        elif t['rule']=='yesno':
            a=[1];b=a[:];b[0]=9
            code='YES' if (bool('False') if n==10 else a[0]==9) else 'NO'
            assert evaluate37(t,code.title()+".")['correct']
            assert not evaluate37(t,code+"..")['correct']
            assert not evaluate37(t,code+" because")['correct']
        else:
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                exec(t['prompt'].split('\n',1)[1],{})
            code=buf.getvalue()
            assert not evaluate37(t,code.rstrip()+' ')['correct']
            assert not evaluate37(t,code.rstrip()+'.')['correct']
        out=evaluate37(t,code)
        assert out['correct'] and out['passed']==out['total'], (t['id'],out,code)
        total+=out['passed']
    t=tasks[0]
    assert evaluate37(t,'```python\n'+SYN[0]+'\n```')['correct']
    assert evaluate37(t,SYN[0].replace('solve(xs)','solve(xs: list[int]) -> int'))['correct']
    for bad in ["import os", "return open('secret')", "return __import__('sys')", "return xs.__class__",
                "return globals()", "return locals()", "return vars()", "return solve.__globals__", "return eval('1')"]:
        out=evaluate37(t,"def solve(xs): "+bad)
        assert out.get('failure')=='policy', (bad,out)
    assert evaluate37(t,"def solve(xs): while")['failure']=='syntax'
    assert evaluate37(t,"def solve(xs):\n while True: pass")['failure'] in ('worker_limit_or_failure','timeout')
    for v,c in [(1,'True'),(0,'False'),([1],'[True]'),([1],'(1,)'),({'x':1},"{'x':True}"),(1,'1.0'),(None,'x')]:
        assert not evaluate37({'tests':[[[],v]]},'def solve(): return '+c)['correct']
    bypass=COMPOSE[0].replace('list(map(digits,xs))','[sum(map(int,str(abs(n)))) for n in xs]')
    assert evaluate37(tasks[36],bypass)['helper_called'] is False
    assert not evaluate37(tasks[36],bypass)['correct']
    assert not evaluate37(tasks[36],COMPOSE[0].replace("return sum", "return 0*sum"))['correct']
    print(f'48/48 reference solutions passed ({total} checks), 12/12 faulty functions rejected, isolation and scoring checks passed')


if __name__=='__main__':
    test37()
