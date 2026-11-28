"""Authored Russian pilot: word retrieval, copying and ordered sentence construction."""
from collections import Counter

# Whole fact and object target are held out together. Explicit grammatical
# forms avoid ambiguous reference answers; this is not free-form conversation.
TRAIN=(
("Мама","читает","книгу"),("Папа","моет","машину"),("Девочка","рисует","кошку"),("Мальчик","строит","башню"),
("Бабушка","печёт","пирог"),("Дедушка","чинит","часы"),("Учитель","открывает","тетрадь"),("Врач","проверяет","горло"),
("Сестра","покупает","хлеб"),("Брат","режет","сыр"),("Повар","варит","суп"),("Садовник","поливает","цветы"),
("Почтальон","несёт","письмо"),("Художник","рисует","картину"),("Музыкант","настраивает","гитару"),("Студент","решает","задачу"),
("Рабочий","красит","стену"),("Плотник","делает","стул"),("Ребёнок","ловит","мяч"),("Друг","собирает","рюкзак"),
("Подруга","заваривает","чай"),("Сосед","выносит","мусор"),("Лена","вытирает","стол"),("Олег","закрывает","дверь"),
("Анна","выбирает","платье"),("Иван","чистит","обувь"),("Вера","складывает","одежду"),("Петя","ищет","ключ"),
("Оля","смотрит","фильм"),("Нина","шьёт","юбку"),("Миша","кормит","собаку"),("Таня","несёт","сумку"),
)
DEV=(
("Мама","печёт","торт"),("Папа","читает","газету"),("Девочка","рисует","дерево"),("Мальчик","собирает","конструктор"),
("Бабушка","варит","кашу"),("Дедушка","чинит","лампу"),("Учитель","проверяет","работу"),("Врач","слушает","сердце"),
("Сестра","покупает","молоко"),("Брат","режет","яблоко"),("Повар","жарит","рыбу"),("Садовник","сажает","розу"),
("Почтальон","несёт","посылку"),("Музыкант","настраивает","пианино"),("Студент","читает","учебник"),("Ребёнок","ловит","бабочку"),
)

def corpus():
    result={}
    for split,facts in (("TRAIN",TRAIN),("DEV",DEV)):
        rows=[]
        for i,(subject,verb,obj) in enumerate(facts):
            sentence=f"{subject} {verb} {obj}."
            stem=subject.lower() if subject not in ("Лена","Олег","Анна","Иван","Вера","Петя","Оля","Нина","Миша","Таня") else subject
            # Hold out objects and whole sentences, but retain common task forms.
            # The question supplies source context; the construction task gives
            # fields and exact order, not a fixed answer bank at inference.
            examples=(
                ("word_copy",f"Повтори слово «{obj}» без кавычек.",obj),
                ("word_context",f"{sentence} Что {verb} {stem}? Ответь одним словом.",obj),
                ("sentence_copy",f"Перепиши предложение без изменений: «{sentence}»",sentence),
                ("sentence_construct",f"Составь предложение в порядке кто — действие — объект. Объект: {obj}. Действие: {verb}. Кто: {subject}. Начни с заглавной буквы, поставь точку.",sentence),
            )
            for task,q,a in examples:
                rows.append({"id":f"{split}-{i:02}-{task}","split":split,"fact_id":f"{split}-{i:02}",
                             "task":task,"q":q,"answer":a})
        result[split]=rows
    validate(result)
    return result

def validate(splits):
    assert len(splits["TRAIN"])==128 and len(splits["DEV"])==64
    tr,dv=splits["TRAIN"],splits["DEV"]
    assert len({r["q"] for r in tr+dv})==192
    assert not {r["answer"] for r in tr}&{r["answer"] for r in dv}
    assert Counter(r["task"] for r in tr)==dict.fromkeys(("word_copy","word_context","sentence_copy","sentence_construct"),32)
    assert Counter(r["task"] for r in dv)==dict.fromkeys(("word_copy","word_context","sentence_copy","sentence_construct"),16)
    assert all(len(r["answer"].split())==(3 if r["task"].startswith("sentence") else 1) for r in tr+dv)
