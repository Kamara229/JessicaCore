"""Frozen four-domain skill transfer set. Only the prompt goes to inference."""
EXAM_CAL = []


def _cal_add(domain, n, kind, prompt, **fields):
    ru = n % 2 == 1
    if kind == 'python':
        prompt = ('Python 3. Только функция solve без импортов. ' if ru else
                  'Python 3. Return only function solve without imports. ') + prompt
    EXAM_CAL.append(dict(id=f'cal-{domain}-{n:02d}', domain=domain,
                         lang='ru' if ru else 'en', kind=kind, prompt=prompt,
                         limit=224 if kind == 'python' or domain == 'logic' else 160,
                         **fields))


_cal_add('code', 1, 'python',
         'Исправь функцию. Верни список целых xs без всех конечных нулей. '
         'Остальные нули сохрани.\ndef solve(xs): return [x for x in xs if x]',
         tests=[[[[]], []],
                [[[0, 0]], []], [[[0, -2, 0, 1, 0, 0]], [0, -2, 0, 1]],
                [[[3]], [3]], [[[0, 1]], [0, 1]], [[[-1, 0]], [-1]]])
_cal_add('data', 1, 'json',
         'Клиент отправил If-None-Match со значением v8. При ответе 304 он берёт '
         'тело из кеша и сохраняет прежнюю версию. Получен 304. Верни только JSON '
         'с полями use_cache (логическое), version (строка), download_bytes '
         '(целое число байтов тела, в этом ответе тела нет).',
         target={'use_cache': True, 'version': 'v8', 'download_bytes': 0})
_cal_add('engineering', 1, 'numbers',
         'На оси X в эскизе пять равноотстоящих центров. Первый при x=-8 мм, '
         'последний при x=64 мм. Укажи шаг и координату четвёртого центра '
         'по возрастанию X. Только два числа через пробел в мм.',
         target=[18, 46])
_cal_add('logic', 1, 'order',
         'Впиши каждую операцию ABCDEF один раз. A сразу после C, E сразу '
         'после B. D раньше C, E раньше A, F раньше B. Подходит любой план. '
         'Только шесть латинских букв без пробелов.',
         nodes='ABCDEF', before=['DC', 'EA', 'FB'], adjacent=['CA', 'BE'])

_cal_add('code', 2, 'output',
         'Python 3. Exact printed output only.\n'
         'f=[lambda: i for i in range(3)]\ng=[lambda i=i: i for i in range(3)]\n'
         'print(f[0](),g[0](),sum(h() for h in f))',
         target='2 0 6')
_cal_add('data', 2, 'sql',
         'SQLite t(team TEXT, x INTEGER). For teams with at least two strictly '
         'positive entries, show team and the sum of positive entries, including '
         'duplicates. Sort by that sum descending, then team ascending. Only SELECT.',
         fixtures=[
             [[['a', 8], ['b', 2], ['c', 5], ['a', None], ['d', 7], ['b', 2],
               ['d', 0], ['c', 1], ['b', -5], ['e', 4], ['e', 2]],
              [['c', 6], ['e', 6], ['b', 4]]],
             [[['y', None], ['x', 1], ['x', 0], ['z', -1], ['w', 4], ['w', -7]], []],
             [[['X', 3], ['X', 1], ['X', 2], ['X', None], ['Y', 3], ['Y', 4]],
              [['Y', 7], ['X', 6]]],
             [[], []]])
_cal_add('engineering', 2, 'numbers',
         'A bore diameter ranges from 12.02 to 12.08 mm. A shaft diameter ranges '
         'from 11.96 to 11.99 mm. Give the minimum and maximum diametral clearance '
         'in micrometres, in that order. Two numbers only.',
         target=[30, 120])
_cal_add('logic', 2, 'slots',
         'Place jobs ABCDE, with loads 3, 2, 4, 2, 1, in shifts 1, 2, 3 '
         'of capacities 4, 5, 3 respectively. B must be in shift 2. '
         'C must be in an earlier shift than A. Return any feasible assignment '
         'as five digits only, in ABCDE order.',
         loads=[3, 2, 4, 2, 1], capacities=[4, 5, 3], forced=[[1, 2]], preceding=[[2, 0]])

_cal_add('code', 3, 'python',
         'solve(xs) возвращает наименьший индекс i (с нуля), при котором целое '
         'xs[i] уже встречалось в списке левее. Если повторов нет, верни -1.',
         tests=[[[[]], -1], [[[8]], -1], [[[5, 2, 2, 5]], 2],
                [[[0, 0, 0]], 1], [[[-1, 1, 0, -1]], 3], [[[8, 9, 7]], -1]])
_cal_add('data', 3, 'python',
         'solve(rows) получает список словарей с полями product (строка), qty и '
         'price (целые). Верни словарь сумм qty*price по product. Учитывай возвраты '
         'с отрицательным qty и оставляй ключи с нулевой суммой.',
         tests=[[[[]], {}],
                [[[dict(product='a', qty=2, price=3), dict(product='b', qty=0, price=9),
                    dict(product='a', qty=-1, price=6)]], {'a': 0, 'b': 0}],
                [[[dict(product='x', qty=-2, price=8), dict(product='X', qty=3, price=5),
                    dict(product='x', qty=1, price=2)]], {'x': -14, 'X': 15}],
                [[[dict(product='z', qty=4, price=0)]], {'z': 0}]])
_cal_add('engineering', 3, 'numbers',
         'Из сплошного бруска 50×30×20 мм удалён сквозной прямоугольный паз '
         'сечением 10×8 мм на всю глубину 20 мм. Какой объём остался в см³? '
         'Только число.',
         target=[28.4])
_cal_add('logic', 3, 'numbers',
         'Работы A и B начинаются в момент 0 и длятся 4 и 7 часов. '
         'После A можно начать C (5 часов). После A и B можно начать D '
         '(1 час). После C и D начинается E (2 часа). Параллельность '
         'не ограничена. Когда самое раннее завершение E? Только число часов.',
         target=[11])

_cal_add('code', 4, 'python',
         'Fix the transpose of a rectangular list of integer rows. Return a '
         'list of lists. Empty input or zero columns yields [].\n'
         'def solve(rows): return rows[::-1]',
         tests=[[[[]], []], [[[[], []]], []], [[[[1, 2, -2]]], [[1], [2], [-2]]],
                [[[[1], [4]]], [[1, 4]]],
                [[[[1, 2, 3], [0, 5, 7]]], [[1, 0], [2, 5], [3, 7]]]])
_cal_add('data', 4, 'python',
         'solve(rows) takes a list of records with string field "id" and integer '
         'field "price". Return the list of IDs sorted by price descending, '
         'then by ID ascending. Keep duplicates. Do not use lambda.',
         tests=[[[[]], []],
                [[[dict(id='q', price=2), dict(id='z', price=4), dict(id='a', price=2),
                    dict(id='q', price=2)]], ['z', 'a', 'q', 'q']],
                [[[dict(id='w', price=-3), dict(id='b', price=0), dict(id='B', price=0)]],
                 ['B', 'b', 'w']],
                [[[dict(id='r', price=1), dict(id='r', price=7), dict(id='p', price=3)]],
                 ['r', 'p', 'r']]])
_cal_add('engineering', 4, 'numbers',
         'In the XY plane rotate point (9, 1) by 90 degrees counterclockwise '
         'around (4, -2). Give its new coordinates as x y, two numbers only.',
         target=[1, 3])
_cal_add('logic', 4, 'order',
         'Replan ABCDEF, once each, after F is moved to the end. '
         'E must immediately precede D. B must precede A and E. '
         'A and D must both precede C. Any valid order, letters only.',
         nodes='ABCDEF', before=['BA', 'BE', 'AC', 'DC'], adjacent=['ED'], last='F')

_cal_add('code', 5, 'output',
         'Python 3. Только точный вывод.\na,b=2,3\nfor _ in range(3):\n'
         '    a,b=b,a+b\nprint(a,b)',
         target='8 13')
_cal_add('data', 5, 'sql',
         'SQLite t(team TEXT, x INTEGER). Выведи team и число различных x без NULL '
         'только для команд, где есть и строго положительные, и строго '
         'отрицательные x. Порядок по team по возрастанию. Только SELECT.',
         fixtures=[
             [[['Z', 1], ['B', 0], ['B', 5], ['Z', -4], ['A', 3],
               ['A', -6], ['A', 3], ['A', None]], [['A', 2], ['Z', 2]]],
             [[['m', None], ['n', -5], ['n', 0], ['j', 2], ['j', 1]], []],
             [[['x', -2], ['x', -1], ['x', 8], ['x', 9], ['x', 0]], [['x', 5]]],
             [[], []]])
_cal_add('engineering', 5, 'numbers',
         'На отрезке 0…100 мм размести ряд отверстий. От крайних центров до '
         'обоих концов нужно минимум 7 мм. Первый центр при x=7 мм, шаг 13 мм '
         'в сторону роста X. Дай максимум отверстий и x последнего центра '
         'в мм. Только два числа через пробел.',
         target=[7, 85])
_cal_add('logic', 5, 'slots',
         'Задания ABCDE требуют 2, 4, 3, 1, 5 часов. Доступно 6, 4, 5 часов '
         'в дни 1, 2, 3 соответственно. D переносится на день 2. '
         'A должна быть в более ранний день, чем E. Выбери допустимый день '
         'для каждого задания. Только пять цифр в порядке ABCDE.',
         loads=[2, 4, 3, 1, 5], capacities=[6, 4, 5], forced=[[3, 2]], preceding=[[0, 4]])

_cal_add('code', 6, 'python',
         'solve(a,b,c,d) returns the length of overlap of the real intervals '
         '[a,b] and [c,d] with integer endpoints, a<=b and c<=d. Return 0 '
         'for no overlap or just touching.',
         tests=[[[1, 3, 3, 9], 0], [[5, 7, -1, 0], 0], [[1, 8, 3, 5], 2],
                [[-6, -1, -3, 7], 2], [[4, 10, 2, 8], 4], [[0, 0, -1, 2], 0]])
_cal_add('data', 6, 'json',
         'API merge patch: include changed fields only, use null to delete. '
         'Current record {"id":18,"label":"Q","archived":false,"note":"keep"}. '
         'Delete label, archive the record, and leave all other fields unchanged. '
         'Return only the JSON patch object.',
         target={'label': None, 'archived': True})
_cal_add('engineering', 6, 'numbers',
         'A uniform L-shaped plate consists of rectangles spanning x=0..6, '
         'y=0..2 and x=0..2, y=2..6. Give the area centroid as x y, '
         'two numbers only.',
         target=[2.2, 2.2])
_cal_add('logic', 6, 'numbers',
         'A takes 3 hours from time 0. B and C follow A in parallel, taking '
         '2 and 6 hours. D takes 5 hours after B. Inspection starts after '
         'both C and D, but the inspector arrives only at hour 12. '
         'The inspection lasts 2 hours. Give earliest finishing time '
         'of inspection in hours from 0, number only.',
         target=[14])
