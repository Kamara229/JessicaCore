"""Contrastive examples for K3-008. Independent of the exam and its evaluator."""

def _learnsets38():
    # Within each group: 8 examples for fitting, followed by 2 for scale selection.
    code = [
        ("Python. Output only: print(len(range(2,10,3)))", "3", "4"),
        ("Python. Верни отсортированную копию списка a. Одна строка с return.",
         "return sorted(a)", "return a.sort()"),
        ("Python. Output only: print(len(list(zip([3,5],[9]))))", "1", "2"),
        ("Python. Факториал для n>0 при f(0)=1. Напиши только return с вызовом f.",
         "return n*f(n-1)", "return n*f(n)"),
        ("Python. Output only: print(2**3**2)", "512", "64"),
        ("Python. Сумма квадратов элементов xs, включая пустой список. Только return.",
         "return sum(x*x for x in xs)", "return sum(xs)**2"),
        ("Python. Is 3 < 2 < 1 true? Only yes/no.", "no", "yes"),
        ("Python. Вставь оператор для объединения множеств a и b: a _ b. Только знак.",
         "|", "&"),
        ("Python. Output only: print('ababa'.count('aba'))", "1", "2"),
        ("Python. Истинно ли all([])? Только yes/no.", "yes", "no"),
    ]
    data = [
        ("JSON. Разрешена завершающая запятая в массиве? Только yes/no.", "no", "yes"),
        ("SQLite: t(x) holds 9,NULL,4. Output of SELECT min(x) FROM t; only the result.",
         "4", "NULL"),
        ("Python. Два столбца строки s разделены табом. Сохрани пустые поля. Только return.",
         r"return s.split('\t')", "return s.split()"),
        ("API responds HTTP 204 with no body. Valid? Only yes/no.", "yes", "no"),
        ("SQLite. Замени NULL в x на 0. Только выражение.",
         "COALESCE(x,0)", "NULLIF(x,0)"),
        ("Python dict d: return price, default 9 only if absent. Keep 0. Just return line.",
         "return d.get('price',9)", "return d.get('price') or 9"),
        ("JSON. Выведи только литерал логической истины.", "true", "True"),
        ("HTTP method to fetch headers without a response body? Method only.", "HEAD", "GET"),
        ("Python. Сколько полей в записи CSV: a,\"b,c\",d? Только число.", "3", "4"),
        ("SQLite: does UNION remove duplicate rows? Only yes/no.", "yes", "no"),
    ]
    engineering = [
        ("Single-start screw, pitch 1.5 mm. Travel in 6 turns? Number in mm only.", "9", "6"),
        ("Сколько см³ в 2 литрах? Только целое число.", "2000", "200"),
        ("A 12-tooth gear drives a 36-tooth gear. Driver speed 90 rpm. Driven rpm only.",
         "30", "270"),
        ("Уклон 5%, горизонтальная проекция 240 мм. Подъём в мм, только число.",
         "12", "120"),
        ("CAD: six evenly spaced holes around a full circle. Angle step in degrees only.",
         "60", "72"),
        ("Кольцо диаметрами 18 и 10 мм. Радиальная толщина в мм, только число.", "4", "8"),
        ("Right triangle, legs 6 and 8. Hypotenuse? Number only.", "10", "14"),
        ("Два наружных зубчатых колеса в прямом зацеплении. Направления противоположны? Только yes/no.",
         "yes", "no"),
        ("CAD: drawing scale 1:4, drawn length 5 mm. Real length in mm only.", "20", "1.25"),
        ("Площадь круга радиуса 3 равна 6π? Только yes/no.", "no", "yes"),
    ]
    logic = [
        ("Из A следует B. B ложно. Обязательно ли A ложно? Только yes/no.", "yes", "no"),
        ("Choose one of 3 finishes and one of 2 sizes. How many combinations? Number only.",
         "6", "5"),
        ("Ровно один из A,B,C выбран. A и C исключены. Только буква выбранного.", "B", "A"),
        ("Permit requires both ID and training. ID alone suffices? Only yes/no.", "no", "yes"),
        ("На столе 2 красных и 4 синих жетона. Сколько минимум взять вслепую без возврата для гарантии красного? Только число.",
         "5", "3"),
        ("Divide 7 whole items equally into 3 sets. How many remain? Number only.", "1", "2"),
        ("Проверки каждые 4 и 6 дней. Сегодня обе. Через сколько дней впервые снова обе? Только число.",
         "12", "24"),
        ("A is older than B, C is older than A. Oldest? One letter.", "C", "B"),
        ("У всех задач есть код. У X нет кода. Может ли X быть задачей? Только yes/no.",
         "no", "yes"),
        ("Seven pairs each contribute one item. Total items? Number only.", "7", "14"),
    ]
    rows = []
    for i in range(10):
        for domain, examples in (("code",code), ("data",data),
                                 ("engineering",engineering), ("logic",logic)):
            prompt, good, bad = examples[i]
            split = "learn" if i < 8 else "dev"
            rows.append(dict(id=f"k38-{split}-{domain}-{i+1:02}", domain=domain,
                             prompt=prompt, good=good, bad=bad))
    return rows[:32], rows[32:]

LEARN38, DEV38 = _learnsets38()
