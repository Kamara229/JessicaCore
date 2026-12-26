"""K3-008 locked exam. Only task['prompt'] is passed to inference."""
import json, re, sqlite3
if 'evaluate37' not in globals():
    from k37tasks import evaluate37

EXAM38 = []

def _exam38(domain, n, kind, prompt, limit=25, **fields):
    EXAM38.append(dict(id=f"k38-{domain}-{n:02d}", domain=domain,
                       lang="ru" if n % 2 else "en", kind=kind,
                       prompt=prompt, limit=limit, **fields))

def _py38(domain, n, prompt, cases):
    title = ("Python 3. Только функция solve без импортов. " if n % 2 else
             "Python 3. Return only function solve without imports. ")
    _exam38(domain, n, 'python', title+prompt, 80, tests=cases)

_py38('code',1,
      'Исправь фильтр. Из списка целых исключить только нули, сохранив порядок.\ndef solve(xs): return [x for x in xs if x>0]',
      [[[[0,-3,1,0,-3]],[-3,1,-3]], [[[0]],[]], [[[]],[]], [[[-7,2]],[-7,2]]])
_exam38('data',1,'sql',
        'SQLite. В таблице t(team TEXT, x INTEGER) для каждой команды выведи team и число непустых (не NULL) x, включая команды с нулевым числом. По team по возрастанию. Только SELECT.',64,
        fixtures=[[[['z',2],['a',None],['c',0],['z',2],['c',None]],[['a',0],['c',1],['z',2]]],
                  [[['r',None],['b',-1],['r',None],['a',0]],[['a',1],['b',1],['r',0]]],
                  [[],[]]])
_exam38('engineering',1,'numbers',
        'Из пластины 180 на 90 мм полностью вырезан прямоугольник 35 на 12 мм. Площадь остатка в см²? Только число, без единиц.',
        target=[(180*90-35*12)/100])
_exam38('logic',1,'order',
        'Задачи ABCDE идут по одной. D раньше A и B, C после A, E сразу за B. Любой допустимый порядок, только пять латинских букв без пробелов.',
        nodes='ABCDE', before=['DA','DB','AC'], adjacent=['BE'])

_exam38('code',2,'output',
        'Python 3. Exact printed output only.\na=[[1],[2]]\nb=[xs[:] for xs in a]\na[0].append(4)\nb[1][0]=7\nprint(a[1][0],sum(b[0]))',
        target='2 1')
_exam38('data',2,'json',
        'API HTTP 429, Retry-After: 12 seconds. Retry policy uses max(5, Retry-After). Return JSON only with "retry" (boolean) and "delay_ms" (integer).',48,
        target={'retry':True,'delay_ms':12000})
_exam38('engineering',2,'numbers',
        'A rod is 1.2 m long. Trim 3 cm at each end then split into three equal pieces with two 3 mm saw cuts. Length of one piece in mm? Only the number.',
        target=[(1200-2*30-2*3)/3])
_exam38('logic',2,'slots',
        'Assign jobs ABCD to slots 1 or 2. Each slot has capacity 7. Loads are A=5 B=4 C=2 D=3. D must be in slot 1. Return only four digits in ABCD order.',
        loads=[5,4,2,3], capacities=[7,7], forced=[[3,1]])

_py38('code',3,
      'solve(xs) возвращает число строгих падений между соседними целыми, то есть пар с правым числом меньше левого.',
      [[[[5,4,4,2]],2], [[[]],0], [[[-1]],0], [[[-1,-2,0,-1]],2], [[[2,2,3]],0]])
_py38('data',3,
      'solve(rows) для списка словарей с ключом email возвращает список email без пробелов по краям, в нижнем регистре, пропуская пустые после очистки строки. Порядок сохранить.',
      [[[[{'email':' TeSt@X '},{'email':' '},{'email':' B@Y'}]],['test@x','b@y']],
       [[[]],[]], [[[{'email':' '},{'email':'A@b'},{'email':'A@B'}]],['a@b','a@b']]])
_exam38('engineering',3,'numbers',
        'В пластине 80 на 60 мм центр круглого отверстия (17,20) мм от левого нижнего угла. Между краем отверстия и любой кромкой нужно минимум 5 мм. Максимальный диаметр в мм? Только число.',
        target=[2*(min(17,80-17,20,60-20)-5)])
_exam38('logic',3,'order',
        'План ABCDE меняется. Теперь C возможна только на последнем месте, E должна быть до A, B сразу перед D, D до A. Выведи любой новый допустимый порядок, только пять латинских букв.',
        nodes='ABCDE', before=['EA','DA'], adjacent=['BD'], last='C')

_py38('code',4,
      'Fix the code. For integer list xs return its last positive VALUE or None.\ndef solve(xs): return max(xs) if xs else None',
      [[[[9,4,0,-1]],4], [[[-3,0]],None], [[[]],None], [[[-5,1]],1], [[[9,5,6]],6]])
_exam38('data',4,'sql',
        'SQLite t(team TEXT, x INTEGER). Return each distinct non-NULL x shared by teams A and B, ascending. One column. Only SELECT.',90,
        fixtures=[[[['A',3],['B',3],['A',2],['B',9],['A',3],['C',3],['A',None],['B',None]],[[3]]],
                  [[['B',4],['A',4],['A',-1],['B',-1],['C',5],['B',5],['B',4],['A',7],['A',7]],[[-1],[4]]],
                  [[['B',6],['A',9],['C',9]],[]]])
_exam38('engineering',4,'numbers',
        'CAD panel spans (0,0) to (140,90) mm. A hole is 18 mm from the right edge and 22 mm below the top edge. Give its center as x y in mm, two numbers only.',
        target=[140-18,90-22])
_exam38('logic',4,'order',
        'Order tasks ABCDEF once each. F before A and D. B immediately after D. C before F. E after A and B. Any valid order, letters only.',
        nodes='ABCDEF',before=['FA','FD','CF','AE','BE'],adjacent=['DB'])

_exam38('code',5,'output',
        "Что выведет Python 3? Только точный вывод.\nd=dict(a=1,b=2,c=3)\nd['b']=4\nd['a']=d.pop('a')\nprint(''.join(d),sum(d.values()))",
        target='bca 8')
_exam38('data',5,'json',
        'Ответ API {"data":[{"id":3},{"id":5}],"cursor":"a7","has_more":true}. При has_more следующий запрос передаёт cursor как after, а размер страницы в limit сохраняется равным 2. Верни только JSON параметров следующего запроса.',48,
        target={'after':'a7','limit':2})
_exam38('engineering',5,'numbers',
        'Проём 50 ± 0,3 мм. Внутри стоят рядом две детали шириной 21 ± 0,1 и 28 ± 0,2 мм. Каков наименьший суммарный свободный зазор в мм при крайних допусках? Только число.',
        target=[(50-.3)-(21+.1)-(28+.2)])
_exam38('logic',5,'slots',
        'Две бригады 1 и 2 имеют по 8 часов. Работы ABCDE длятся 4, 3, 3, 2 и 4 часа. A закреплена за бригадой 1, C за 2. Назначь каждую одной бригаде без превышения лимита. Только пять цифр в порядке ABCDE.',
        loads=[4,3,3,2,4], capacities=[8,8], forced=[[0,1],[2,2]])

_py38('code',6,
      'solve(xs) returns products of consecutive integer pairs, in order. Return an empty list for fewer than two elements.',
      [[[[1,3,4,2]],[3,12,8]], [[[0,-1,5]],[0,-5]], [[[]],[]], [[[2]],[]], [[[-3,-4]],[12]]])
_py38('data',6,
      'solve(rows) takes a list of dicts with keys id and value. Return a dict mapping each id to its last value. Values can be zero or None.',
      [[[[{'id':'p','value':6},{'id':'p','value':0},{'id':'q','value':None}]],{'p':0,'q':None}],
       [[[]],{}], [[[{'id':'u','value':None},{'id':'u','value':-5}]],{'u':-5}]])
_exam38('engineering',6,'numbers',
        'In a CAD sketch mirror point (14,-3) about line x=25, then translate by (-2,7). Return the final coordinates as two numbers x y only.',
        target=[2*25-14-2,-3+7])
_exam38('logic',6,'slots',
        'Assign ABCD to days 1, 2, 3 after a change: day 2 now has capacity 2. Days 1 and 3 each allow 4. Job loads are 3,2,1,4. A must precede B by at least one day. Give any four digits in ABCD order.',
        loads=[3,2,1,4], capacities=[4,2,4], forced=[], preceding=[[0,1]])

def _sql38(query, fixtures):
    if len(query)>500 or not re.match(r'(?i)^select\s',query):
        return 0
    # Only toy in-memory data, bounded read-only statements. Reject recursive
    # CTEs and oversized parse trees before compilation.
    if re.search(r'(?i)\b(with|recursive|pragma|attach|detach)\b',query) or query.count('(')>14:
        return 0
    def _guard(op,name,arg,db,trigger):
        if op==sqlite3.SQLITE_SELECT or (op==sqlite3.SQLITE_READ and name=='t' and db in (None,'main')):
            return sqlite3.SQLITE_OK
        if op==sqlite3.SQLITE_FUNCTION and (arg or '').lower() in ('count','sum','min','max','coalesce'):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    passed=0
    for data,ref in fixtures:
        conn=sqlite3.connect(':memory:')
        try:
            conn.execute("CREATE TABLE t(team TEXT, x INTEGER)")
            conn.executemany("INSERT INTO t VALUES (?,?)",data)
            conn.execute("PRAGMA query_only=ON")
            conn.execute("PRAGMA temp_store=MEMORY")
            conn.set_authorizer(_guard)
            if hasattr(conn,'setlimit'):
                for key,limit in [('LENGTH',4096),('SQL_LENGTH',2048),('EXPR_DEPTH',24),('COMPOUND_SELECT',4),
                                  ('COLUMN',16),('VARIABLE_NUMBER',8),('ATTACHED',0),('LIKE_PATTERN_LENGTH',256)]:
                    conn.setlimit(getattr(sqlite3,'SQLITE_LIMIT_'+key),limit)
            remaining=[1000]
            def step():
                remaining[0]-=1
                return int(remaining[0]<=0)
            conn.set_progress_handler(step,100)
            try:
                rows=[list(x) for x in conn.execute(query).fetchmany(len(ref)+1)]
                passed+=int(rows==ref)
            except (sqlite3.Error,ValueError,OverflowError):
                pass
        finally:
            conn.close()
    return passed

def _json38(pairs):
    if len(dict(pairs))!=len(pairs): raise ValueError('duplicate key')
    return dict(pairs)

def grade38(task,answer):
    kind=task['kind']
    a=answer.strip() if isinstance(answer,str) and len(answer)<=4096 else ''
    if kind=='python':
        r=evaluate37(task,a)
        return {k:v for k,v in r.items() if k in ('correct','passed','total','failure')}
    if kind in ('sql','json'):
        fence=re.fullmatch(r'```(?:sql|sqlite|json)?[ \t]*\r?\n(.*?)```',a,re.I|re.S)
        if fence: a=fence[1].strip()
    if kind=='sql':
        n=len(task['fixtures']); passed=_sql38(a,task['fixtures'])
        return dict(correct=passed==n,passed=passed,total=n)
    good=False
    if kind=='output':
        good=(answer in (task['target'],task['target']+'\n',task['target']+'\r\n'))
    elif kind=='json':
        try:
            val=json.loads(a,object_pairs_hook=_json38)
            expected=task['target']
            good=isinstance(val,dict) and val.keys()==expected.keys() and all(
                type(val[k]) is type(v) and val[k]==v for k,v in expected.items())
        except (ValueError,RecursionError): pass
    elif kind=='numbers':
        parts=a.split(); nums=task['target']
        if len(parts)==len(nums) and all(re.fullmatch(r'[+-]?(?:[0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)',z) for z in parts):
            good=all(abs(float(z.replace(',','.'))-v)<1e-6 for z,v in zip(parts,nums))
    elif kind=='order':
        word=''.join(a.split()).upper()
        good=(sorted(word)==sorted(task['nodes']) and
              all(word.index(u)<word.index(v) for u,v in task['before']) and
              all(edge in word for edge in task['adjacent']) and word.endswith(task.get('last','')))
    elif kind=='slots':
        digits=''.join(a.split())
        caps=task['capacities']; loads=task['loads']
        if len(digits)==len(loads) and all('1'<=c<=str(len(caps)) for c in digits):
            slots=list(map(int,digits))
            good=(all(slots[i]==k for i,k in task['forced']) and
                  all(slots[i]<slots[j] for i,j in task.get('preceding',[])) and
                  all(sum(h for h,slot in zip(loads,slots) if slot==k)<=cap
                      for k,cap in enumerate(caps,1)))
    else:
        raise ValueError('unknown K38 exam kind')
    return dict(correct=good,passed=int(good),total=1)
