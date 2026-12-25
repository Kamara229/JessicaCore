"""Frozen K3-007. Only prompt goes to the model. No expected values enter candidate processes."""
import json, re, subprocess, sys

TASKS37 = []


def _task37(domain, number, prompt, pairs, *, helper=None, checks=None, yesno=False):
    ru = number % 2 == 0
    t = dict(id=f"k37-{domain}-{number:02}", domain=domain, lang="ru" if ru else "en")
    if domain == "semantics":
        if yesno:
            t["rule"] = "yesno"
            suffix = " Ответь только yes или no." if ru else " Reply only yes or no."
            t["prompt"] = prompt + suffix
        else:
            t["rule"] = "stdout"
            prefix = ("Что напечатает Python 3? Только точный вывод, без оформления." if ru else
                      "What does Python 3 print? Give the exact output only, without formatting.")
            t["prompt"] = prefix + "\n" + prompt
        t["expected"] = pairs
    else:
        if helper:
            intro = ("Python 3. Только две функции без импортов. solve должна вызывать вторую функцию." if ru else
                     "Python 3. Give only two functions without imports. solve must call the other function.")
            t.update(helper=helper, helper_tests=checks)
        elif domain == "repair":
            intro = ("Исправь код на Python 3. Только исправленная функция без импортов." if ru else
                     "Fix this Python 3 code. Return only the corrected function without imports.")
        else:
            intro = ("Python 3. Напиши только функцию без импортов." if ru else
                     "Python 3. Write just the function without imports.")
        t.update(prompt=intro+"\n"+prompt, tests=pairs)
    TASKS37.append(t)


def _s37(i, prompt, pairs):
    _task37("synthesis", i, prompt, pairs)


_s37(1, "solve(xs) returns the longest run length of equal adjacent integers in a list, or 0 for an empty list.", [
    [[[]],0], [[[0]],1], [[[-1,-1,0,-1]],2], [[[2,3,3,3]],3], [[[4,4,4,4]],4], [[[1,2,1,2]],1]])
_s37(2, "solve(s) возвращает индекс первого символа строки, встретившегося ровно один раз, или -1. Индексы с нуля, регистр важен.", [
    [[""],-1], [["abc"],0], [["aabbc"],4], [["абба"],-1], [["аАа"],1], [["x yyx"],1]])
_s37(3, "solve(xs,k) returns a list of integers xs rotated left by k places. Negative k rotates right. Empty input yields [].", [
    [[[],3],[]], [[[4],-5],[4]], [[[1,2,3],4],[2,3,1]], [[[1,2,3],-1],[3,1,2]], [[[9,0],0],[9,0]], [[[2,1,0],-6],[2,1,0]]])
_s37(4, "solve(xs) возвращает список сумм всех непустых начальных отрезков списка целых чисел в порядке увеличения длины.", [
    [[[]],[]], [[[-3]],[-3]], [[[2,0,-5]],[2,2,-3]], [[[0,0]],[0,0]], [[[1,2,3,4]],[1,3,6,10]]])
_s37(5, "solve(s) returns a bool indicating whether a string of '(' and ')' is balanced. Empty is balanced.", [
    [[""],True], [[")("],False], [["(())()"],True], [["(()"],False], [["())("],False], [["()()"],True]])
_s37(6, "solve(xs) возвращает второе по величине различное целое число в списке или None, если разных чисел меньше двух.", [
    [[[]],None], [[[1]],None], [[[2,2]],None], [[[4,2,4,-2]],2], [[[-7,-1,-3]],-3], [[[0,1]],0]])
_s37(7, "solve(s,sub) returns the number of overlapping occurrences of the nonempty string sub in s. Case matters.", [
    [["","a"],0], [["aaa","aa"],2], [["ababa","aba"],2], [["AbA","a"],0], [["abc","abc"],1], [["a","aa"],0]])
_s37(8, "solve(xs,t) возвращает bool, есть ли в списке целых xs два элемента с разными индексами и суммой t.", [
    [[[],0],False], [[[3],6],False], [[[3,3],6],True], [[[-2,5,1],3],True], [[[1,2,4],8],False], [[[0,0],0],True]])
_s37(9, "solve(xs,k) returns the maximum sum of k consecutive integers in the list xs. Return None if k<=0 or k exceeds its length.", [
    [[[],1],None], [[[2,3],0],None], [[[1],-1],None], [[[-5,-1,-3],2],-4], [[[1,-2,5,4],2],9], [[[2,-2],2],0], [[[1],2],None]])
_s37(10, "solve(s) возвращает строку из слов s в обратном порядке через один пробел. Разделители слов — любые пробельные символы.", [
    [[""],""], [["  \t"],""], [[" один  два\nтри "],"три два один"], [["X!"],"X!"], [["a\nb\tc"],"c b a"]])
_s37(11, "solve(a,b) returns a sorted list of integers present in both lists. Keep each value as many times as its smaller frequency.", [
    [[[],[1]],[]], [[[4,4,1],[1,4,4,4]],[1,4,4]], [[[2,1],[3]],[]], [[[0,-1,-1],[-1,0]],[-1,0]], [[[1,1],[1]],[1]]])
_s37(12, "solve(xs) возвращает список всех индексов (с нуля), где целое число строго больше обоих соседей. Крайние элементы пропусти.", [
    [[[]],[]], [[[5]],[]], [[[1,2]],[]], [[[2,4,4,1]],[]], [[[1,3,1,2,0]],[1,3]], [[[-4,-1,-5]],[1]]])


def _r37(i, goal, signature, buggy, pairs):
    _task37("repair", i, goal+"\ndef solve("+signature+"):\n    "+buggy.replace("\n","\n    "), pairs)


_r37(1, "Return the last zero-based index of t in the integer list xs, or -1.", "xs,t",
     "return xs.index(t) if t in xs else -1", [
    [[[],5],-1], [[[0],0],0], [[[1,2,1],1],2], [[[2,2,3,3],2],1], [[[-1,0],2],-1]])
_r37(2, "Верни список всех нечётных целых из xs в исходном порядке. Отрицательные тоже учитывай.", "xs",
     "return [x for x in xs if x>0 and x%2]", [
    [[[]],[]], [[[-3,-1]],[-3,-1]], [[[4,0,-4]],[]], [[[-3,2,1,1]],[-3,1,1]], [[[3]],[3]]])
_r37(3, "Return a bool indicating if the integer list xs is nondecreasing. Empty lists qualify.", "xs",
     "return all(a<b for a,b in zip(xs,xs[1:]))", [
    [[[]],True], [[[2]],True], [[[0,0,1]],True], [[[1,3,2]],False], [[[-3,-3,-3]],True]])
_r37(4, "Верни строку s без ровно одного начального префикса p, если он есть. Пустой префикс ничего не меняет.", "s,p",
     "return s.lstrip(p)", [
    [["абабв","аб"],"абв"], [["xy","yx"],"xy"], [["","a"],""], [["hello",""],"hello"], [["xxx","x"],"xx"], [["ab","ab"],""]])
_r37(5, "Return the count of integer elements in the closed interval [a,b]. If a>b return 0.", "xs,a,b",
     "return sum(a < x < b for x in xs)", [
    [[[],0,1],0], [[[1,2,3],1,3],3], [[[0,0,3],0,0],2], [[[-1,0,2],2,-1],0], [[[-3,-2,-2,0],-2,-1],2]])
_r37(6, "Верни список последовательных блоков длины k из списка xs. Последний неполный блок сохрани. k>0.", "xs,k",
     "return [xs[i:i+k] for i in range(0,len(xs)-k+1,k)]", [
    [[[],3],[]], [[[1,2,3],2],[[1,2],[3]]], [[[9],4],[[9]]], [[[1,2],1],[[1],[2]]], [[[1,2,3,4],2],[[1,2],[3,4]]]])
_r37(7, "Return the integer ceiling of a/b for signed integer a and positive integer b, without rounding errors.", "a,b",
     "return a//b", [
    [[0,3],0], [[6,3],2], [[-5,2],-2], [[1,10],1], [[-6,2],-3], [[9007199254740993,2],4503599627370497]])
_r37(8, "Верни список соседних разностей xs[i+1]-xs[i] для всех пар соседей в списке целых.", "xs",
     "return [xs[i]-xs[i+1] for i in range(len(xs)-1)]", [
    [[[]],[]], [[[2]],[]], [[[1,4,0]],[3,-4]], [[[2,2]],[0]], [[[-5,-2,-8]],[3,-6]]])
_r37(9, "Return a dictionary mapping each string in xs to its frequency. Keys are case-sensitive.", "xs",
     "d={}\nfor x in xs: d[x]=1\nreturn d", [
    [[[]],{}], [[["x","x"]],{"x":2}], [[["","a","A","a"]],{"":1,"a":2,"A":1}], [[["я","я","я"]],{"я":3}], [[["z"]],{"z":1}]])
_r37(10, "Верни наименьшее неотрицательное целое, которого нет в списке целых xs.", "xs",
     "i=1\nwhile i in xs: i+=1\nreturn i", [
    [[[]],0], [[[1,2,3]],0], [[[0,1,2]],3], [[[-1,0,2]],1], [[[4,1,0,1]],2]])
_r37(11, "Return the first longest string in xs. Return None for an empty list.", "xs",
     "best=None\nfor x in xs:\n    if best is None or len(x)>=len(best): best=x\nreturn best", [
    [[[]],None], [[[""]],""], [[["abc","zyx"]],"abc"], [[["e","bb","aa"]],"bb"], [[["a","xyz"]],"xyz"]])
_r37(12, "Верни bool, совпадают ли две строки как наборы символов с учётом кратности. Порядок не важен, регистр важен.", "a,b",
     "return set(a)==set(b)", [
    [["",""],True], [["aab","abb"],False], [["ba","ab"],True], [["A","a"],False], [["x","xx"],False], [[" бб","б б"],True]])


def _p37(i, source, output):
    _task37("semantics", i, source, output)


_p37(1,"a=[[1]]*3\na[1].append(0)\nprint(a)","[[1, 0], [1, 0], [1, 0]]")
_p37(2,"print(-17//5, -17%5, 17%-5)","-4 3 -3")
_p37(3,"print('abcde'[-2::-2] + 'xyz'[1:])","dbyz")
_p37(4,"a=[1,2,3]\na[1:2]=[4,5]\nprint(a[::-1])","[3, 5, 4, 1]")
_p37(5,"d={True:'t', 1:'i', 1.0:'f'}\nprint(len(d), d[True])","1 f")
_p37(6,"x=7\ny=[x*x for x in range(4) if x%2]\nprint(x, y)","7 [1, 9]")
_p37(7,"def f(x,a=[]):\n    a.append(x)\n    return len(a)\nprint(f(1), f(2,[]), f(3))","1 1 2")
_p37(8,"print('A..B.'.split('.'))","['A', '', 'B', '']")
_p37(9,"it=iter([2,4,6])\nprint(next(it), sum(it), sum(it))","2 10 0")
_p37(10,"print(0 or [] or 'нет', 3 and 0, sep=':')","нет:0")
_task37("semantics",11,"In Python 3, does bool('False') evaluate to True?", "yes",yesno=True)
_task37("semantics",12,"В Python 3 после a=[1]; b=a[:]; b[0]=9 будет ли a[0] равно 9?", "no",yesno=True)


def _c37(i, name, prompt, cases, helper_cases):
    _task37("composition",i,prompt,cases,helper=name,checks=helper_cases)


_c37(1,"digits","digits(n) returns the digit sum of abs(n). solve(xs) returns a list of digit sums of all integers in xs in order.", [
    [[[]],[]], [[[-17,0,23]],[8,0,5]], [[[999,19]],[27,10]], [[[7,-10,7]],[7,1,7]]], [
    [[0],0], [[-1203],6], [[77],14]])
_c37(2,"clean","clean(s) убирает пробелы по краям и приводит строку к нижнему регистру. solve(xs) возвращает список очищенных непустых строк в исходном порядке.", [
    [[[]],[]], [[["  ","a"," A "]],["a","a"]], [[["  ПрИвет  МИР  ",""]],["привет  мир"]], [[["Z","y"]],["z","y"]]], [
    [[""],""], [[" Б  В "],"б  в"], [["ZZ"],"zz"]])
_c37(3,"clamp","clamp(x) bounds an integer to [0,100]. solve(xs) returns the sum after clamping every item of the integer list.", [
    [[[]],0], [[[-1,10,101]],110], [[[100,0,99]],199], [[[125,127,-9]],200]], [
    [[-2],0], [[50],50], [[103],100]])
_c37(4,"odd","odd(x) возвращает bool, нечётно ли целое x. solve(rows) возвращает список количеств нечётных чисел в каждой строке списка списков.", [
    [[[]],[]], [[[[],[1,2,-3]]],[0,2]], [[[[0,4],[3,3],[]]],[0,2,0]], [[[[-1]]],[1]]], [
    [[-7],True], [[0],False], [[6],False]])
_c37(5,"span","span(xs) returns max minus min of a nonempty integer list. solve(rows) returns the largest span of nonempty rows, or 0 if none.", [
    [[[]],0], [[[[],[]]],0], [[[[2,5],[0,-6],[]]],6], [[[[3],[-7]]],0]], [
    [[[9]],0], [[[-9,-5]],4], [[[2,9,1]],8]])
_c37(6,"initial","initial(s) возвращает первую букву непустого слова в верхнем регистре. solve(s) возвращает инициалы слов строки слитно. Слова разделяются пробельными символами.", [
    [[""],""], [["\tдом   кот "],"ДК"], [["alpha Beta gamma"],"ABG"], [[" я "],"Я"]], [
    [["дом"],"Д"], [["Fox"],"F"], [["я"],"Я"]])
_c37(7,"square","square(x) returns x squared. solve(xs) returns the sum of squared differences between consecutive integers in xs.", [
    [[[]],0], [[[3]],0], [[[1,4,3]],10], [[[-3,-3,2]],25]], [
    [[0],0], [[-5],25], [[11],121]])
_c37(8,"vowels","vowels(s) считает английские гласные aeiou в любом регистре. solve(xs) возвращает список строк из xs с минимум двумя такими гласными в исходном порядке.", [
    [[[]],[]], [[["sky","A","ae"]],["ae"]], [[["Ice","OO",""]],["Ice","OO"]], [[["ou","ou","Y"]],["ou","ou"]]], [
    [["Y"],0], [["AAe"],3], [["book"],2]])
_c37(9,"factor","factor(n) returns the smallest divisor greater than 1 of integer n>=2. solve(xs) returns the prime numbers in xs in input order. All inputs are between 2 and 500.", [
    [[[]],[]], [[[2,4,5,9]],[2,5]], [[[49,121,25]],[]], [[[11,11,13,15]],[11,11,13]]], [
    [[2],2], [[21],3], [[49],7], [[17],17]])
_c37(10,"pair","pair(a,b) возвращает список из двух целых в порядке неубывания. solve(xs) разбивает список целых на непересекающиеся пары с начала и возвращает список упорядоченных таким способом пар. Одинокий хвост отбрось.", [
    [[[]],[]], [[[3]],[]], [[[5,1,-1,2,9]],[[1,5],[-1,2]]], [[[4,4,3,-1]],[[4,4],[-1,3]]]], [
    [[2,1],[1,2]], [[0,0],[0,0]], [[-3,-2],[-3,-2]]])
_c37(11,"suffix","suffix(s) returns the text after the last dot, or '' if no dot. solve(xs) returns the sorted list of distinct nonempty suffixes of the strings in xs, case-sensitive.", [
    [[[]],[]], [[["file","a.","a.b.c"]],["c"]], [[[".zip","a.txt","b.zip"]],["txt","zip"]], [[["x.B",".b",".."]],["B","b"]]], [
    [["x"],""], [["a.b.c"],"c"], [[".a"],"a"], [["a."],""]])
_c37(12,"sign","sign(x) возвращает целое -1, 0 или 1 по знаку целого x. solve(xs) возвращает число пар соседних элементов разного знака, ноль считается отдельным знаком.", [
    [[[]],0], [[[1]],0], [[[-1,0,0,2,-3]],3], [[[1,2,3,-2,-1]],1]], [
    [[-123],-1], [[0],0], [[9],1]])

# Only arguments cross the boundary. Rebuild globals on each case. Restrict the
# actual AST (including annotations), imports, attributes, builtins and resources.
_WORKER37 = r"""
import ast,builtins,json,resource,sys
for limit,value in (("CPU",1),("AS",128*1024*1024),("FSIZE",0),("CORE",0),("NOFILE",8),("NPROC",0)):
    if hasattr(resource,"RLIMIT_"+limit):
        resource.setrlimit(getattr(resource,"RLIMIT_"+limit),(value,value))
data=json.load(sys.stdin)
helper=data["helper"]
names={"solve"} | ({helper} if helper else set())
try:
    tree=ast.parse(data["source"])
    compiled=compile(tree,"<candidate>","exec",dont_inherit=True)
except (SyntaxError,ValueError,RecursionError):
    print('{"error":"syntax"}')
    sys.exit()
allowed=set(("Module FunctionDef arguments arg Return Assign AnnAssign AugAssign For While If Break Continue Pass Expr "
 "Name Load Store Constant List Tuple Dict Set Subscript Slice BinOp UnaryOp BoolOp Compare IfExp Call Attribute "
 "ListComp SetComp DictComp GeneratorExp comprehension Add Sub Mult Div FloorDiv Mod Pow UAdd USub Not And Or Eq "
 "NotEq Lt LtE Gt GtE In NotIn Is IsNot BitAnd BitOr BitXor Invert LShift RShift keyword Starred JoinedStr FormattedValue").split())
attrs=set(("append extend insert pop get items keys values lower upper casefold isalpha isdigit isspace isalnum "
 "count index find rfind rindex add sort reverse copy fromkeys strip lstrip rstrip startswith endswith "
 "removeprefix removesuffix split rsplit splitlines partition rpartition join replace update setdefault discard "
 "remove union difference intersection clear capitalize title islower isupper isdecimal").split())
safe={k:getattr(builtins,k) for k in ("range len sum min max sorted set list tuple dict int str bool abs all any "
 "enumerate zip reversed map filter divmod round float ord chr pow bin hex oct next iter frozenset slice").split()}
def require(v):
    if not v:
        print('{"error":"policy"}')
        sys.exit()
require(len(tree.body)==len(names) and all(type(f)==ast.FunctionDef for f in tree.body))
require({f.name for f in tree.body}==names)
for f in tree.body:
    require(not (f.decorator_list or f.args.defaults or f.args.kwonlyargs or f.args.vararg or f.args.kwarg or getattr(f,"type_params",None)))
    for a in [f.returns]+[v.annotation for v in f.args.posonlyargs+f.args.args]:
        if a is not None:
            require(all(type(n).__name__ in {"Name","Constant","Tuple","Load","Subscript","BinOp","BitOr"} for n in ast.walk(a)))
for i,n in enumerate(ast.walk(tree)):
    require(i<600 and type(n).__name__ in allowed)
    if isinstance(n,ast.FunctionDef): require(n in tree.body)
    if isinstance(n,(ast.Name,ast.arg)):
        identifier=n.id if isinstance(n,ast.Name) else n.arg
        require(identifier=="_" or not identifier.startswith("_"))
        if isinstance(n,ast.arg) or isinstance(n.ctx,ast.Store): require(identifier not in names)
    if isinstance(n,ast.Attribute): require(n.attr in attrs and isinstance(n.ctx,ast.Load))
    if isinstance(n,ast.keyword): require(n.arg is not None and not n.arg.startswith("_"))
    if isinstance(n,ast.Constant): require(type(n.value) in (int,float,str,bool,type(None)))
    if isinstance(n,ast.Call):
        require(isinstance(n.func,ast.Attribute) or (isinstance(n.func,ast.Name) and n.func.id in (names|safe.keys())))
    if isinstance(n,ast.comprehension): require(not n.is_async)
def audit(event,args):
    if event in ("open","import","compile","subprocess.Popen","os.system") or (event=="exec" and args[0] is not compiled):
        raise PermissionError
sys.addaudithook(audit)
def wire(x,depth=0):
    if depth>6: raise ValueError
    t=type(x)
    if t in (int,str,bool,type(None)):
        if t is str and len(x)>512 or t is int and x.bit_length()>256: raise ValueError
        return x
    if t is list and len(x)<=64: return [wire(v,depth+1) for v in x]
    if t is dict and len(x)<=64 and all(type(k) is str and len(k)<=128 for k in x):
        return {k:wire(v,depth+1) for k,v in x.items()}
    raise ValueError
def run(name,args):
    global_used=[False]
    g={"__builtins__":safe.copy()}
    exec(compiled,g,g)
    if helper and name=="solve":
        real=g[helper]
        def checked(*a,**kw):
            global_used[0]=True
            return real(*a,**kw)
        g[helper]=checked
    out=g[name](*args)
    blob=json.dumps(wire(out),ensure_ascii=True)
    if len(blob)>2048: raise ValueError
    return [True,global_used[0],json.loads(blob)]
result=[]
for name,args in data["calls"]:
    try: result.append(run(name,args))
    except Exception: result.append([False,False,None])
print(json.dumps({"rows":result}))
"""


def _same37(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(a,list):
        return len(a)==len(b) and all(_same37(x,y) for x,y in zip(a,b))
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(_same37(a[k],b[k]) for k in a)
    return a==b


def evaluate37(task,answer):
    """Count full tasks and individual cases. Accept one trailing newline in stdout."""
    if "expected" in task:
        actual=answer if isinstance(answer,str) else ""
        if task.get("rule")=="yesno":
            actual=actual.strip().casefold().removesuffix(".")
            correct=actual in ("yes","no") and actual==task["expected"]
        else:
            actual=actual.removesuffix("\r\n") if actual.endswith("\r\n") else actual.removesuffix("\n")
            correct=actual==task["expected"]
        return dict(actual=actual[:512],correct=correct,passed=int(correct),total=1)
    helper=task.get("helper")
    cases=[("solve",a,v) for a,v in task["tests"]]+[(helper,a,v) for a,v in task.get("helper_tests",[])]
    def reject(reason):
        return dict(correct=False,passed=0,total=len(cases),executed=False,syntax_ok=reason not in ("syntax","oversize"),failure=reason)
    if not isinstance(answer,str) or len(answer)>4096:
        return reject("oversize")
    code=answer.strip()
    fence=re.fullmatch(r"```(?:python|py|python3)?[ \t]*\r?\n(.*?)```",code,re.I|re.S)
    if fence:
        code=fence.group(1).strip()
    payload=dict(source=code,helper=helper,calls=[[name,args] for name,args,_ in cases])
    try:
        p=subprocess.run([sys.executable,"-I","-S","-B","-c",_WORKER37],input=json.dumps(payload).encode(),
                         stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=4,env={},cwd="/",close_fds=True)
        if p.returncode or len(p.stdout)>65536:
            return reject("worker_limit_or_failure")
        result=json.loads(p.stdout)
        if "error" in result:
            return reject(result["error"])
        rows=result["rows"]
        if len(rows)!=len(cases):
            return reject("incomplete")
        passed=sum(ok and _same37(v,expected) for (ok,_,v),(_,_,expected) in zip(rows,cases))
        linked=not helper or any(row[1] for row in rows[:len(task["tests"])])
        if not linked:
            passed=sum(ok and _same37(v,expected) for (ok,_,v),(name,_,expected) in zip(rows,cases) if name==helper)
        return dict(correct=linked and passed==len(cases),passed=passed,total=len(cases),syntax_ok=True,executed=True,
                    **({"helper_called":linked} if helper else {}))
    except subprocess.TimeoutExpired:
        return reject("timeout")
    except (ValueError,KeyError,TypeError,OSError):
        return reject("worker_error")
