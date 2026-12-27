"""Offline checks for paired targets. Never run generated Python source."""
import ast
import csv
import json
import math
import re
import sqlite3
from itertools import product
from k3cal_data import DEV_CAL, LEARN_CAL
from k37tasks import TASKS37
from k38exam import EXAM38


def check():
    domains = ['code', 'data', 'engineering', 'logic']
    all_rows = LEARN_CAL + DEV_CAL
    for split, rows, count in [('learn', LEARN_CAL, 16), ('dev', DEV_CAL, 4)]:
        assert [r['domain'] for r in rows] == domains * count
        for i, row in enumerate(rows):
            assert row['id'] == f"k3cal-{split}-{row['domain']}-{i//4+1:02}"
            assert set(row) == {'prompt', 'good', 'bad', 'domain', 'id'}
            assert bool(re.search('[А-Яа-яЁё]', row['prompt'])) == (i//4 % 2 == 0)
            good, bad = row['good'], row['bad']
            assert good and bad and not (good.startswith(bad) or bad.startswith(good))
            for answer in (good, bad):
                if answer.startswith('return '):
                    ast.parse('def f():\n    '+answer)
    def norm(s):
        return ' '.join(s.casefold().split())
    prompts = {norm(r['prompt']) for r in all_rows}
    assert len(prompts) == 80
    assert prompts.isdisjoint(norm(r['prompt']) for r in TASKS37+EXAM38)
    decisions = {r[k] for r in LEARN_CAL for k in ('good', 'bad')}
    for r in DEV_CAL:
        for k in ('good','bad'):
            if r[k].startswith('return '):
                assert any(s.split('(')[0] == r[k].split('(')[0] for s in decisions)
            else:
                assert r[k] in decisions

    def bank(domain):
        return [r for r in all_rows if r['domain']==domain]
    def verify(domain, targets):
        assert len(targets)==20
        for row, value in zip(bank(domain), targets):
            assert row['good']==str(value), row['id']

    a = [4,1,3]
    sorted(a)
    verify('code', [
        len(range(7,0,-2)), math.prod([]), a[0], "return s.splitlines()",
        len({-x for x in (-1,1,1)}), "return sorted(xs,key=len)", [8,9,4].pop(1),
        "return any(s.startswith('#') for s in xs)", len('a\tb'.expandtabs(4)),
        "def solve(xs): return [s for s in xs if s]", len(list(zip([2,3],[5]))), 'hi=mid', 0, '<', 'bisect_left',
        sum(x%3 for x in [3,4,5]), 18 >> 2, len('xxxy'.replace('xx','')),
        'return all(xs)', sum([True,False,True])**3,
    ])
    assert not all(['','b']) and any(['','b'])
    assert [s for s in [""," ","a"] if s]==[" ","a"]
    assert [a for a in product((1,2),repeat=3) if a[0]==2 and
            all(sum(n for w,n in zip(a,(4,5,1)) if w==j)<=5 for j in (1,2))]==[(2,1,2)]
    assert 'first row\nnext row'.splitlines() == ['first row','next row']

    rows = bank('data')
    with sqlite3.connect(':memory:') as db:
        db.executescript('''
            CREATE TABLE t(dt INTEGER);
            INSERT INTO t VALUES (NULL),(3);
            CREATE TABLE a(x INTEGER);
            CREATE TABLE b(x INTEGER);
            INSERT INTO a VALUES (8),(1),(8);
            INSERT INTO b VALUES (1);
        ''')
        for pos, expected in [(4,[(None,)]), (9,[(1,),(1,),(8,),(8,)])]:
            for arm in ('good','bad'):
                assert rows[pos][arm].startswith('SELECT ')
                assert (sorted(db.execute(rows[pos][arm])) == expected) == (arm=='good')
        def query(expr, values):
            sql=f'WITH t(x) AS (VALUES {values}) SELECT {expr}'
            val = db.execute(sql).fetchone()[0]
            return 'NULL' if val is None else val
        verify('data', [
            query('count(DISTINCT x) FROM t', '(7),(NULL),(7),(1)'),
            json.dumps({'active':False},separators=(',',':')),
            len(next(csv.reader(['7,"Рим, Италия",,x']))), "return row['tags']+[t]",
            rows[4]['good'], 4-2, "d['item']['x']",
            query('x FROM t ORDER BY x DESC LIMIT 1 OFFSET 1','(7),(7),(2)'),
            math.ceil(101/25), rows[9]['good'], r"return s.split('\t')",
            len(json.loads('[[],[1,2],null]')), 2*3, 450*600//900,
            "return [r['sku'] for r in rows]",
            query('sum(x) FROM t WHERE x NOT IN (4,NULL)','(1),(NULL),(4)'),
            query('max(x)-min(x) FROM t','(3),(5),(5)'), len(range(0,31,10)),
            len(json.loads('{"x":[3,4],"y":null}')),
            query('abs(min(x)) FROM t','(-6),(9),(4)')
        ])
    assert json.loads(rows[1]['bad'])['active'] is not False
    verify('engineering', [
        18*2//2, 90*15//45, (3*100//100)**2, 16//2, 18030-17980, int(4*1.5),
        300*4//100, f"{-4} {3}", 30*80//100, 2**3,
        'yes' if 420-1<=419<=420+2 else 'no', 'no', 180*(8-2)//8, 26-2*3,
        (120+2+10+1)/10, 72//8, round(4*math.tan(math.pi/4)), 3*2, 18//2, 12*15//10,
    ])

    assignments = list(product([False, True], repeat=3))
    def yn(value):
        return 'yes' if value else 'no'
    verify('logic', [
        yn(all(not x for x,y,_ in assignments if (not x or y) and not y)),
        yn(any(not q for p,q,r in assignments if p and not r and p+q+r==2)),
        math.lcm(3,4), "LJK", 4+1, yn(True ^ True), "212", math.ceil(11/5),
        yn(any(x+y==1 for x,y,_ in assignments if not (x and y))),
        max(4,2)+2, sum(sum(bits)==1 for bits in assignments), 'no',
        5*2-3, 8//2, 'no', 'yes', yn((1+2)%7==2), yn(7>=3*2), 8,
        math.ceil((11-6)/2),
    ])
    print('Calibration data OK: four balanced domains, 64 fit + 16 dev, 80 verified targets')


if __name__ == '__main__':
    check()
