"""Frozen curriculum, validation and final test definitions for K3-003."""
import random,re,hashlib
from collections import Counter
DOMAINS=("math","logic","code","ru","context")
def item(split,d,i,p,a,reason=None):
    prompt=p+" Answer with only the final answer."
    z=dict(id=f"{split}-{d}-{i}",domain=d,prompt=prompt,expected=str(a),answer=str(a),source="verified_synthetic")
    if reason:z["reason"]=reason
    return z
def curriculum(split,counts,offset):
    out=[]
    cities=["Пермь","Тула","Тверь","Омск","Казань","Уфа","Самара","Томск","Курск","Псков","Ростов","Иркутск"]
    for d,count in zip(DOMAINS,counts):
        for i in range(count):
            n=offset+i; a=11+n%97;b=2+(n//3)%23;c=1+n%19
            if split=="val":a=111+i;b=24+i%11
            if split=="test":a=151+i;b=36+i%13
            if d=="math":
                if i%4==0:p=f"Calculate {a} + {b} * {c}.";v=a+b*c;why=f"{b} × {c} = {b*c}; {a} + {b*c} = {v}."
                elif i%4==1:p=f"A shop has {a} boxes containing {b} pens each; {c} pens break. How many usable pens remain?";v=a*b-c;why=f"{a} × {b} = {a*b}; subtract {c} to get {v}."
                elif i%4==2:p=f"Calculate ({a} + {b}) * {c}.";v=(a+b)*c;why=f"{a}+{b}={a+b}; multiply by {c} to get {v}."
                else:p=f"There are {a*b} objects divided evenly into {b} groups. How many per group?";v=a;why=f"{a*b}/{b}={a}."
                out.append(item(split,d,i,f"Problem {n}: {p}",v,why))
            elif d=="logic":
                x,y,z=f"p{n}",f"q{n}",f"r{n}";k=i%4
                p=[f"All {x} are {y}. No {y} are {z}. Can a {x} be a {z}?",f"Every {x} is a {y}, every {y} is a {z}. Must every {x} be a {z}?",f"{x} precedes {y}; {y} precedes {z}. Can {z} precede {x}?",f"{x} is taller than {y}; {y} taller than {z}. Is {x} taller than {z}?"][k]
                out.append(item(split,d,i,p+" yes/no.",["no","yes","no","yes"][k]))
            elif d=="code":
                k=i%4;p=[f"print(sum(range({a})) % {b})",f"print(({a} // {b}) + {c})",f"print(len(set([{a},{b},{a},{c},{b}])))",f"print(sum(x*x for x in range({b})) % {c})"][k]
                v=[sum(range(a))%b,a//b+c,len({a,b,c}),sum(x*x for x in range(b))%c][k]
                out.append(item(split,d,i,f"Code example {n}. What does this Python print? {p}",v))
            elif d=="ru":
                cs=[cities[(n+j*3)%len(cities)] for j in range(3)];pos=n%3
                out.append(item(split,d,i,f"Запись {n}: перечислены города {', '.join(cs)}. Назови город номер {pos+1}.",cs[pos]))
            else:
                p=f"Record {n}: file alpha has {a} rows, file beta has {b+c} rows, file gamma has {a+b} rows. Which file has {b+c} rows?";v="beta"
                if len({a,b+c,a+b})!=3:p=f"Record {n}: alpha has {a} rows, beta has {b+c} rows, gamma has {a+b} rows. How many rows does beta contain?";v=b+c
                out.append(item(split,d,i,p,v))
    return out
def protocol():
    train=curriculum("train",[800,500,700,300,200],10000)
    val=curriculum("val",[10]*5,50000)
    test=curriculum("test",[20]*5,90000)
    sets=[{x["prompt"] for x in y} for y in (train,val,test)]
    assert len(train)==2500 and len(val)==50 and len(test)==100
    assert all(len(s)==len(y) for s,y in zip(sets,(train,val,test)))
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    return train,val,test
def features(prompt,n=256):
    # Deterministic hashing, no ground-truth domain passed to routing inference.
    tokens=re.findall(r"[a-zа-яё]+|[0-9]+|[^\w\s]",prompt.lower())
    a=[0.0]*n
    for t in tokens:
        j=int.from_bytes(hashlib.blake2s(t.encode(),digest_size=4).digest(),"little")%n;a[j]+=1
    scale=max(1.,sum(x*x for x in a)**.5)
    return [x/scale for x in a]
