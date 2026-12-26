"""K38 independent checks. This file is never part of the inference payload."""
from k38exam import EXAM38, grade38
from collections import Counter
from itertools import product,permutations
import json

answers=[
    'def solve(xs): return [x for x in xs if x != 0]',
    'SELECT team, COUNT(x) FROM t GROUP BY team ORDER BY team',
    '157.8','DACBE',
    '2 1','{"retry":true,"delay_ms":12000}','378','2121',
    'def solve(xs): return sum(a>b for a,b in zip(xs,xs[1:]))',
    'def solve(rows): return [r["email"].strip().lower() for r in rows if r["email"].strip()]',
    '24','EBDAC',
    'def solve(xs): return next((x for x in xs[::-1] if x>0),None)',
    "SELECT x FROM t WHERE team='A' AND x IS NOT NULL INTERSECT SELECT x FROM t WHERE team='B' ORDER BY x;",
    '122 68','CFDBAE',
    'bca 8','{"after":"a7","limit":2}','0,4','12221',
    'def solve(xs): return [a*b for a,b in zip(xs,xs[1:])]',
    'def solve(rows): return {r["id"]:r["value"] for r in rows}',
    '34 4','1213'
]
assert len(answers)==len(EXAM38)==len({t['id'] for t in EXAM38})==len({t['prompt'] for t in EXAM38})==24
for part in range(0,24,4):
    assert {t['domain'] for t in EXAM38[part:part+4]}=={'code','data','engineering','logic'}
assert set(Counter((t['domain'],t['lang']) for t in EXAM38).values())=={3}
assert json.loads(json.dumps(EXAM38))==EXAM38
for i,(task,answer) in enumerate(zip(EXAM38,answers)):
    val=grade38(task,answer)
    assert val['correct'] and val['passed']==val['total']>0,(task['id'],val)
    for bad in ('',None,'wrong','-10','###'*2000):
        assert not grade38(task,bad)['correct'],(task['id'],bad)
    if task['kind']=='slots':
        samples=product('123'[:len(task['capacities'])],repeat=len(task['loads']))
    elif task['kind']=='order':
        samples=permutations(task['nodes'])
    else:continue
    ok={''.join(x) for x in samples if grade38(task,''.join(x))['correct']}
    assert answer in ok and len(ok)<20 and len(ok)>=1,(task['id'],ok)
for index,bad in [(1,'SELECT team, COUNT(*) FROM t GROUP BY team ORDER BY team'),
                  (1,'SELECT 1; SELECT 2;'),(1,'SELECT randomblob(10000)'),
                  (5,'{"retry":1,"delay_ms":12000}'),(5,'{"retry":true,"delay_ms":12,"delay_ms":12000}'),
                  (13,'SELECT DISTINCT x FROM t ORDER BY x'),(19,'11111'),(23,'2113')]:
    assert not grade38(EXAM38[index],bad)['correct']
assert grade38(EXAM38[13],"SELECT DISTINCT x FROM t WHERE team='A' AND x IN (SELECT x FROM t WHERE team='B') ORDER BY x")['correct']
assert grade38(EXAM38[3],'DBEAC')['correct']
assert grade38(EXAM38[11],'BDEAC')['correct']
print('K38_EXAM_OK',len(EXAM38))
