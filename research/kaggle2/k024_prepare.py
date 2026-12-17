from pathlib import Path
import sys
batch=int(sys.argv[1])
assert batch in range(4)
p=Path('k023r_remote.py')
s=p.read_text()
tasks=[]
for i in range(6):
    n=10+6*batch+i
    tasks.extend([
    (1,f"ru{n}","dialog",f"Покупатель заказал {n} книг, три вернул. Сколько оставил? Ответь числом.",str(n-3)),
    (1,f"en{n}","logic",f"All {n} cars are red. No red car is electric. Can one of these cars be electric? Answer yes or no.","no"),
    (1,f"py{n}","code",f"Python: print(sum(range({n}))). Give only the integer.",str(n*(n-1)//2)),
    (1,f"ctx{n}","context"," ".join(f"Код {j} равен {j*n}." for j in range(1,26))+f" Чему равен код {i+7}? Ответь числом.",str(n*(i+7)))])
def sub(src,a,b):
    assert src.count(a)==1,a
    return src.replace(a,b)
s=sub(s,'            r["benchmark"]={"protocol"',f'            if profile=="activation":tasks={tasks!r}\n            r["benchmark"]={{"protocol"')
s=sub(s,'tasks,context=512,budget=64,answer_budget=96','tasks,context=2048,budget=48,answer_budget=32')
s=sub(s,'                if trace.is_file():','''                for start in range(0,len(observed),400):
                    checkpoint("k24_ids",{"ids":observed[start:start+400].tolist()})
                if trace.is_file():''')
compile(s,str(p),'exec')
p.write_text(s)
q=Path('k023r_native.py')
v=q.read_text()
assert v.count('32768')==3
q.write_text(v.replace('32768','250000'))
