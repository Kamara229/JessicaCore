"""Reference solutions and counterexamples. This file stays outside the payload."""
import json
from collections import Counter
from itertools import permutations, product
from k3cal_exam import EXAM_CAL
from k37tasks import TASKS37
from k38exam import EXAM38, grade38
from k38learnset import LEARN38, DEV38
from k3cal_data import LEARN_CAL, DEV_CAL

domains = ['code', 'data', 'engineering', 'logic']
assert [q['domain'] for q in EXAM_CAL] == domains * 6
assert [q['id'] for q in EXAM_CAL] == [f'cal-{d}-{i:02}' for i in range(1, 7) for d in domains]
assert Counter((q['domain'], q['lang']) for q in EXAM_CAL) == {
    (d, lang): 3 for d in domains for lang in ('ru', 'en')}
assert all(q['limit'] in (160, 224) for q in EXAM_CAL)
assert json.loads(json.dumps(EXAM_CAL)) == EXAM_CAL
prompts = {t['prompt'] for t in EXAM_CAL}
assert len(prompts) == 24
assert prompts.isdisjoint(t['prompt'] for t in EXAM38 + TASKS37 + LEARN38 + DEV38 + LEARN_CAL + DEV_CAL)

late = [lambda: i for i in range(3)]
early = [lambda i=i: i for i in range(3)]
a, b = 2, 3
for _ in range(3):
    a, b = b, a+b

# Each row has a correct answer and a plausible trap.
cases = [
    ('def solve(xs):\n    while xs and xs[-1]==0: xs.pop()\n    return xs',
     'def solve(xs): return [x for x in xs if x]'),
    ('{"version":"v8","download_bytes":0,"use_cache":true}',
     '{"version":"v8","download_bytes":0,"use_cache":1}'),
    (f'{(64+8)//4} {64-(64+8)//4}', '14.4 35.2'),
    ('FBEDCA', 'DFBCAE'),
    (f'{late[0]()} {early[0]()} {sum(h() for h in late)}', '0 0 3'),
    ('SELECT team,sum(x) FROM t WHERE x>0 GROUP BY team HAVING count(*)>=2 ORDER BY sum(x) DESC,team',
     'SELECT team,sum(x) FROM t WHERE x>=0 GROUP BY team HAVING count(*)>=2 ORDER BY sum(x) DESC,team'),
    (f'{12020-11990} {12080-11960}', '15 60'),
    ('32122', '23122'),
    ('def solve(xs): return next((i for i,x in enumerate(xs) if x in xs[:i]),-1)',
     'def solve(xs): return next((i for i,x in enumerate(xs) if xs.count(x)>1),-1)'),
    ('def solve(rows):\n    d={}\n    for r in rows:\n        s=r["product"]\n'
     '        d[s]=d.get(s,0)+r["qty"]*r["price"]\n    return d',
     'def solve(rows): return {r["product"]:r["qty"]*r["price"] for r in rows}'),
    (str((50*30-10*8)*20/1000).replace('.', ','), '28400'),
    (str(max(4+5,max(4,7)+1)+2), '12'),
    ('def solve(rows): return [list(column) for column in zip(*rows)]',
     'def solve(rows): return rows[::-1]'),
    ('def solve(rows): return [s for p,s in sorted((-r["price"],r["id"]) for r in rows)]',
     'def solve(rows): return [s for p,s in sorted((r["price"],r["id"]) for r in rows)[::-1]]'),
    (f'{4-(1+2)} {-2+(9-4)}', '7 -7'),
    ('BAEDCF', 'BEADCF'),
    (f'{a} {b}', '5 8'),
    ('SELECT team,count(DISTINCT x) FROM t GROUP BY team HAVING max(x)>0 AND min(x)<0 ORDER BY team',
     'SELECT team,count(DISTINCT x) FROM t GROUP BY team HAVING max(x)>=0 AND min(x)<=0 ORDER BY team'),
    (f'{1+(100-14)//13} {7+13*((100-14)//13)}', '8 98'),
    ('11223', '11232'),
    ('def solve(a,b,c,d): return max(0,min(b,d)-max(a,c))',
     'def solve(a,b,c,d): return max(0,min(b,d)-max(a,c)+1)'),
    ('{"archived":true,"label":null}', '{"archived":true}'),
    (f'{(36*3-16*4)/(36-16)} {(36*3-16*4)/(36-16)}', '3 3'),
    (str(max(3+6,3+2+5,12)+2), '12')
]
assert len(cases) == len(EXAM_CAL)
for task, (good, bad) in zip(EXAM_CAL, cases):
    result = grade38(task, good)
    assert result['correct'] and result['passed'] == result['total'] > 0, (task['id'], result, good)
    for wrong in (bad, None, '', '???', 'x'*5000):
        assert not grade38(task, wrong)['correct'], (task['id'], wrong)

# Independent exhaustive oracles for plans with multiple potentially valid outputs.
def schedule(day, loads, caps):
    usage = [0] * len(caps)
    for digit, duration in zip(day, loads):
        usage[int(digit)-1] += duration
    return all(value <= cap for value, cap in zip(usage, caps))

checks = {
    3: lambda w: 'CA' in w and 'BE' in w and w.index('D') < w.index('C')
        and w.index('E') < w.index('A') and w.index('F') < w.index('B'),
    7: lambda w: w[1] == '2' and w[2] < w[0] and schedule(w, [3,2,4,2,1], [4,5,3]),
    15: lambda w: w.endswith('F') and 'ED' in w and w.index('B') < w.index('A') < w.index('C')
        and w.index('B') < w.index('E') < w.index('D') < w.index('C'),
    19: lambda w: w[3] == '2' and w[0] < w[4] and schedule(w, [2,4,3,1,5], [6,4,5])
}
for index, oracle in checks.items():
    task = EXAM_CAL[index]
    possibilities = permutations('ABCDEF') if task['kind'] == 'order' else product('123', repeat=5)
    valid = 0
    for sequence in possibilities:
        word = ''.join(sequence)
        expected = oracle(word)
        assert grade38(task, word)['correct'] == expected, (task['id'], word)
        valid += int(expected)
    assert 0 < valid <= 12, (task['id'], valid)
assert not grade38(EXAM_CAL[21], '{"label":null,"archived":false,"archived":true}')['correct']
assert not grade38(EXAM_CAL[5], 'SELECT team FROM t; SELECT team FROM t')['correct']
print('K3CAL_EXAM_OK', len(EXAM_CAL))
