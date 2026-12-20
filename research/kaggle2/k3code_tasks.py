"""Small executable programming diagnostic, frozen before inference."""
import ast, json, re, subprocess, sys
TASKS=[
dict(id="trace-old-1",domain="trace",prompt="What does Python print? print(sum(x*x for x in range(18)) % 6). Give only the integer.",expected="3"),
dict(id="trace-old-2",domain="trace",prompt="What does Python print? print(sum(x*x for x in range(22)) % 7). Give only the integer.",expected="0"),
dict(id="trace-new-1",domain="trace",prompt="What does Python print? print(sum(i*i for i in range(9)) % 7). Give only the integer.",expected=str(sum(i*i for i in range(9))%7)),
dict(id="semantics-1",domain="semantics",prompt="Python: a=[1,2]; b=a; b.append(3); print(len(a)). Give only the integer.",expected="3"),
dict(id="semantics-2",domain="semantics",prompt="Python: print([x for x in range(6) if x%2==0][-1]). Give only the integer.",expected="4"),
dict(id="semantics-3",domain="semantics",prompt="Python: print({'a': 1}.get('b', 9)). Give only the integer.",expected="9"),
dict(id="write-1",domain="synthesis",prompt="Write a Python function solve(xs) returning the sum of all positive even integers in xs. Return only the function, no imports.",tests=[([[-3,2,4,0,9]],6),([[]],0),([[-2,-4]],0),([[2,2,6]],10)]),
dict(id="write-2",domain="synthesis",prompt="Write a Python function solve(s) returning True if s is a palindrome ignoring case, else False. Input is a string with no spaces. Return only the function, no imports.",tests=[(["Racecar"],True),(["ab"],False),([""],True),(["aBA"],True)]),
dict(id="write-3",domain="synthesis",prompt="Write a Python function solve(xs) returning a new list with duplicates removed, preserving first occurrence. Elements are integers. Return only the function, no imports.",tests=[([[3,1,3,2,1]],[3,1,2]),([[]],[]),([[1,1,1]],[1]),([[0,-1,0]],[0,-1])]),
dict(id="fix-1",domain="repair",prompt="Fix this Python function so solve(xs) returns the number of items strictly greater than 10. Return only corrected function, no imports.\ndef solve(xs):\n    return sum(x >= 10 for x in xs)",tests=[([[10,11,12]],2),([[10]],0),([[]],0),([[1,100]],1)]),
dict(id="fix-2",domain="repair",prompt="Fix this Python function so solve(xs) returns the smallest value of a nonempty integer list, even if all are positive. Return only corrected function, no imports.\ndef solve(xs):\n    best=0\n    for x in xs:\n        if x<best: best=x\n    return best",tests=[([[3,9,5]],3),([[-5,-2]],-5),([[8]],8),([[0,1]],0)]),
dict(id="fix-3",domain="repair",prompt="Fix this Python binary search function so solve(xs,t) returns the index of t in a sorted list of distinct ints or -1. Return only corrected function, no imports.\ndef solve(xs,t):\n    lo,hi=0,len(xs)-1\n    while lo<hi:\n        m=(lo+hi)//2\n        if xs[m]==t: return m\n        if xs[m]<t: lo=m+1\n        else: hi=m-1\n    return -1",tests=[([[1,4,8],8],2),([[1,4,8],1],0),([[2],2],0),([[],3],-1),([[1,2,4],3],-1)])
]
# Generated text is untrusted. Only a single plain function plus restricted syntax/builtins.
WORKER=r"""
import ast,json,sys,resource
resource.setrlimit(resource.RLIMIT_CPU,(1,1))
resource.setrlimit(resource.RLIMIT_AS,(128*1024*1024,128*1024*1024))
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
resource.setrlimit(resource.RLIMIT_NOFILE,(10,10))
data=json.load(sys.stdin)
tree=ast.parse(data["code"])
assert len(tree.body)==1 and isinstance(tree.body[0],ast.FunctionDef)
f=tree.body[0]
assert f.name=="solve" and not f.decorator_list and not f.args.defaults and not f.args.kw_defaults and not f.returns
allowed=set("Module FunctionDef arguments arg Return Assign AnnAssign AugAssign For While If Break Continue Pass Expr Name Load Store Constant List Tuple Dict Set Subscript Slice BinOp UnaryOp BoolOp Compare IfExp Call Attribute ListComp SetComp DictComp GeneratorExp comprehension Add Sub Mult Div FloorDiv Mod Pow UAdd USub Not And Or Eq NotEq Lt LtE Gt GtE In NotIn Is IsNot".split())
attrs={"append","extend","get","items","keys","values","lower","upper","casefold","count","index","add","sort","reverse","copy","fromkeys"}
for n in ast.walk(tree):
    assert type(n).__name__ in allowed
    if isinstance(n,ast.Name):assert not n.id.startswith("_")
    if isinstance(n,ast.arg):assert not n.arg.startswith("_") and n.annotation is None
    if isinstance(n,ast.Attribute):assert n.attr in attrs
    if isinstance(n,ast.Constant):assert isinstance(n.value,(int,float,str,bool,type(None))) and len(str(n.value))<10000
safe={k:__builtins__[k] if isinstance(__builtins__,dict) else getattr(__builtins__,k) for k in ("range","len","sum","min","max","sorted","set","list","tuple","dict","int","str","bool","abs","all","any","enumerate","zip","reversed")}
g={"__builtins__":safe}
exec(compile(tree,"candidate","exec"),g,g)
passed=0
for args,expected in data["tests"]:
    out=g["solve"](*args)
    passed+=type(out)==type(expected) and out==expected
print(json.dumps({"passed":passed,"total":len(data["tests"])}))
"""
def evaluate(task,answer):
    if "expected" in task:
        actual=answer.strip().strip(" `*.\n")
        return {"correct":actual==task["expected"],"actual":actual}
    m=re.search(r"```(?:python|py)?\s*\n(.*?)```",answer,re.S|re.I)
    code=(m.group(1) if m else answer).strip()
    try:ast.parse(code)
    except SyntaxError:return {"correct":False,"syntax_ok":False,"passed":0,"total":len(task["tests"])}
    try:
        p=subprocess.run([sys.executable,"-I","-S","-c",WORKER],input=json.dumps({"code":code,"tests":task["tests"]}),capture_output=True,text=True,timeout=4,env={})
        if p.returncode!=0:return {"correct":False,"syntax_ok":True,"executed":False,"passed":0,"total":len(task["tests"]),"failure":"restricted execution rejected or failed"}
        out=json.loads(p.stdout);return dict(out,correct=out["passed"]==out["total"],syntax_ok=True,executed=True)
    except (subprocess.TimeoutExpired,ValueError):return {"correct":False,"syntax_ok":True,"executed":False,"passed":0,"total":len(task["tests"])}
