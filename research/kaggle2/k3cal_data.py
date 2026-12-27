"""Four equally weighted curricula. Pairs differ at a meaningful choice in the answer."""

def _make_cal_sets():
    # Each list alternates Russian and English. The last four rows are for
    # selecting the calibration strength. They never enter the fitted matrix.
    code = [
        ("Python 3. Что напечатает код? Только вывод.\nprint(len(range(7,0,-2)))", "4", "3"),
        ("Python. A loop multiplies acc by each item. What initial integer also gives the empty product? Integer only.", "1", "0"),
        ("Python 3. Только вывод.\na=[4,1,3]\nb=sorted(a)\nprint(a[0])", "4", "1"),
        ("Python. Fix the return line to keep spaces within lines of text s. Return the list of lines, omitting line breaks. Use one return line.",
         "return s.splitlines()", "return s.split()"),
        ("Python 3. Только вывод.\nprint(len({-x for x in (-1,1,1)}))", "2", "3"),
        ("Python. Sort strings xs by length without modifying xs. One return line.",
         "return sorted(xs,key=len)", "return xs.sort(key=len)"),
        ("Python 3. Только вывод.\na=[8,9,4]\nprint(a.pop(1))", "9", "8"),
        ("Python. Test if at least one string in xs starts with '#'. Only the return line.",
         "return any(s.startswith('#') for s in xs)", "return all(s.startswith('#') for s in xs)"),
        ("Python 3. Только вывод.\nprint(len('a\\tb'.expandtabs(4)))", "5", "6"),
        ("Python. Repair the function so it excludes empty strings but preserves spaces. Only the function. def solve(xs): return [s for s in xs if s.strip()]", "def solve(xs): return [s for s in xs if s]", "def solve(xs): return [s for s in xs if s.strip()]"),
        ("Python 3. Только вывод.\nprint(len(list(zip([2,3],[5]))))", "1", "2"),
        ("Ascending distinct array. Binary search uses [lo,hi) and mid=(lo+hi)//2. If a[mid]>target, update one bound. Assignment only.",
         "hi=mid", "lo=mid+1"),
        ("Python 3. Сколько раз вызовется f? Только число.\ndef f(): return 9\nprint(5 or f())", "0", "1"),
        ("Python. With i>=0, guard access to xs[i+1]. Fill the operator in i+1 _ len(xs). Only the operator.", "<", ">"),
        ("Python 3. Для поиска индекса в отсортированном списке со вставкой слева при равенстве выбери bisect_left или bisect_right. Только имя.",
         "bisect_left", "bisect_right"),
        ("Python 3. Exact output only.\nprint(sum(x%3 for x in [3,4,5]))", "3", "6"),
        # Dev
        ("Python 3. Только вывод.\nprint(18 >> 2)", "4", "3"),
        ("Python. Output only.\nprint(len('xxxy'.replace('xx','')))", "2", "3"),
        ("Python 3. Проверка, что все строки в xs непустые, включая истинный ответ для пустого списка. Только строка return.",
         "return all(xs)", "return any(xs)"),
        ("Python 3. Exact output only.\nprint(sum([True,False,True])**3)", "8", "6"),
    ]
    data = [
        ("SQLite. В t(x) записаны 7, NULL, 7, 1. Только число из SELECT count(DISTINCT x) FROM t.", "2", "3"),
        ("API accepts a field only as a JSON boolean. Encode false as an object with key active. Compact JSON only.",
         '{"active":false}', '{"active":"false"}'),
        ('CSV. Сколько полей в записи 7,"Рим, Италия",,x? Только число.', "4", "5"),
        ("Python. row contains a key 'tags' with a list. Return a new list with one extra tag t, keeping row unchanged. One return line.",
         "return row['tags']+[t]", "return row['tags'].append(t)"),
        ("SQLite. Найди строки t, где поле dt не задано и содержит NULL. Только SELECT.",
         "SELECT * FROM t WHERE dt IS NULL", "SELECT * FROM t WHERE dt = NULL"),
        ("API contract permits at most 4 attempts including the first. Two calls have failed. How many attempts remain? Digit only.", "2", "1"),
        ("JSON. Объект имеет два уровня. Как получить поле x из объекта item в словаре d на Python? Только выражение.",
         "d['item']['x']", "d['item.x']"),
        ("SQLite. t(x) holds 7,7,2. What value does this query return? SELECT x FROM t ORDER BY x DESC LIMIT 1 OFFSET 1. Number only.", "7", "2"),
        ("API. На странице 25 записей. Сколько страниц для 101 записи? Только число.", "5", "4"),
        ("SQLite. Combine tables a(x) and b(x) keeping all duplicate rows. Only the SELECT statement.",
         "SELECT x FROM a UNION ALL SELECT x FROM b", "SELECT x FROM a UNION SELECT x FROM b"),
        ("Python. Строка s хранит два столбца через табуляцию. Сохрани пустые значения. Только строка return.",
         r"return s.split('\t')", "return s.split()"),
        ("JSON. How many items are in the outer array [[],[1,2],null]? Number only.", "3", "2"),
        ("SQLite. В таблице a две строки с k=1, у b три с k=1. Других записей нет. Сколько строк вернёт a JOIN b USING(k)? Только число.", "6", "5"),
        ("API resizes images to a maximum width of 600 px. The source is 900 by 450. Preserve aspect ratio. Output height in px only.", "300", "450"),
        ("Python. Для списка записей rows верни список значений поля sku в исходном порядке, включая повторы. Только строка return.",
         "return [r['sku'] for r in rows]", "return {r['sku'] for r in rows}"),
        ("SQLite. t(x) holds 1,NULL,4. Output of SELECT sum(x) FROM t WHERE x NOT IN (4,NULL)? Use NULL for a null result.", "NULL", "1"),
        # Dev
        ("SQLite. В t(x) записаны 3,5,5. Только число из SELECT max(x)-min(x) FROM t.", "2", "3"),
        ("API emits one batch every 10 seconds, starting at t=0. Number of batches received by t=30 inclusive? Digit only.", "4", "3"),
        ("Сколько ключей у объекта JSON {\"x\":[3,4],\"y\":null}? Только число.", "2", "1"),
        ("SQLite. t(x) holds -6,9,4. What is SELECT abs(min(x)) FROM t? Number only.", "6", "4"),
    ]
    engineering = [
        ("В CAD окружность диаметром 18 мм масштабируют относительно её центра в 2 раза. Радиус после операции в мм? Только число.", "18", "36"),
        ("A gear with 15 teeth turning at 90 rpm drives a gear with 45 teeth. Output rpm, number only.", "30", "270"),
        ("Одна сторона квадрата на плане равна 3 см. Масштаб 1 к 100. Реальная площадь в м²? Только число.", "9", "3"),
        ("CAD. A semicircular arc joins endpoints 16 mm apart. Radius in mm? Number only.", "8", "16"),
        ("Полный допуск длины от 17,98 до 18,03 мм. Ширина поля допуска в мкм? Только число.", "50", "30"),
        ("A single-start screw travels 1.5 mm per turn. Travel after 4 full turns, mm only.", "6", "4"),
        ("Уклон 4%, горизонтальная проекция 300 мм. Подъём в мм? Только число.", "12", "75"),
        ("CAD. A sketch point (3,4) rotates 90 degrees counterclockwise about the origin. Give x y only.", "-4 3", "4 -3"),
        ("В CAD прямой отрезок 30 мм укоротили с одного конца на 20%. Остаток в мм? Только число.", "24", "6"),
        ("A 5 cm cube is scaled uniformly by 2. By what factor does its volume increase? Factor only.", "8", "6"),
        ("Размер 42 мм имеет верхнее отклонение +0,2 и нижнее −0,1 мм. Допустимо ли ровно 41,9 мм? Только yes или no.", "yes", "no"),
        ("Two external gears mesh directly. If one rotates clockwise, does the other rotate clockwise as viewed from the same side? Only yes or no.", "no", "yes"),
        ("CAD. У правильного восьмиугольника восемь равных углов. Величина внутреннего угла в градусах? Только число.", "135", "45"),
        ("The outer diameter of a tube is 26 mm. Each wall is 3 mm thick. Inside diameter in mm only.", "20", "23"),
        ("В узле втулка 12 ± 0,2 мм и кольцо 1 ± 0,1 мм стоят последовательно. Максимальная общая длина, только число в мм.", "13.3", "13.1"),
        ("CAD. A rectangular face has area 72 square mm and width 8 mm. Length in mm, number only.", "9", "8"),
        # Dev
        ("В CAD фаска на прямом углу под 45° имеет катет 4 мм. Второй катет в мм? Только число.", "4", "8"),
        ("A CAD stack has three sheets of 2 mm each with no gaps. Height in mm, number only.", "6", "5"),
        ("На чертеже ось симметрии детали делит ширину 18 мм пополам. Расстояние от оси до края в мм? Только число.", "9", "8"),
        ("A toy CAD block occupies 12 cubic cm at density 1.5 g per cubic cm. Mass in grams, number only.", "18", "8"),
    ]
    logic = [
        ("Из X следует Y. Y ложно. Обязательно ли X ложно? Только yes или no.", "yes", "no"),
        ("Exactly two of P,Q,R are selected. P is mandatory and R is excluded. Is Q optional? Only yes or no.", "no", "yes"),
        ("Поезда двух маршрутов отправляются каждые 3 и 4 часа. Сейчас выехали вместе. Через сколько часов отправления впервые совпадут снова? Только число.", "12", "7"),
        ("Jobs J, K and L share one lathe. K follows both other jobs and J follows L. Give the job order as three letters only.", "LJK", "JLK"),
        ("В ящике 2 красных и 4 синих жетона. Сколько минимум взять вслепую без возврата для гарантии красного? Только число.", "5", "3"),
        ("The plan needs either X or Y, but not both. Both X and Y are scheduled. Is this allowed? Only yes or no.", "no", "yes"),
        ("Есть два окна по 5 часов. Работы X, Y, Z длятся 4, 5 и 1 час. X закреплена за вторым окном. Дай номера окон в порядке XYZ, только три цифры.", "212", "211"),
        ("Each box fits at most 5 rolls. There are 11 rolls. Minimum number of boxes? Number only.", "3", "2"),
        ("Предложение приняли тогда и только тогда, когда оба эксперта за. Его отклонили. Мог один эксперт быть за? Только yes или no.", "yes", "no"),
        ("Two crews start at time 0. First crew works for 4 hours and the second for 2. After both finish, a single 2 hour joint setup is needed. Earliest completion hour only.", "6", "8"),
        ("Код состоит из трёх битов. Сколько кодов содержат ровно одну единицу? Только число.", "3", "6"),
        ("One person always lies and the other always tells the truth. Can they both answer yes to the same unambiguous factual question? Only yes or no.", "no", "yes"),
        ("В пятидневном плане по две проверки в день. Три проверки отменены. Сколько осталось? Только число.", "7", "8"),
        ("Eight machines are available. Each job locks two machines. How many simultaneous jobs can run? Number only.", "4", "6"),
        ("X раньше Y, Y раньше Z. Можно ли выполнить Z в первой половине дня, если X доступна только после обеда того же дня? Все работы за один день. Только yes или no.", "no", "yes"),
        ("Every amber key opens door B. Key P is amber. Is it guaranteed that P opens B? Only yes or no.", "yes", "no"),
        # Dev
        ("Вчера был понедельник. Будет ли послезавтра среда? Только yes или no.", "no", "yes"),
        ("A route needs 3 tickets per passenger. Two passengers have 7 tickets together. Can both go? Only yes or no.", "yes", "no"),
        ("В кругу 8 человек. Каждый передаёт жетон соседу справа. Сколько передач совершит один жетон до возврата к владельцу? Только число.", "8", "4"),
        ("A plan must cut spending from 11 to at most 6. The only change permitted saves 2 per use. Minimum uses? Number only.", "3", "2"),
    ]
    rows = []
    for i in range(20):
        split = "learn" if i < 16 else "dev"
        number = i+1 if i < 16 else i-15
        for domain, bank in (("code", code), ("data", data), ("engineering", engineering), ("logic", logic)):
            prompt, good, bad = bank[i]
            rows.append(dict(id=f"k3cal-{split}-{domain}-{number:02}", domain=domain, prompt=prompt, good=good, bad=bad))
    return rows[:64], rows[64:]


LEARN_CAL, DEV_CAL = _make_cal_sets()
