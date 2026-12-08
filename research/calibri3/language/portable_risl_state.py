"""Lossless JSON checkpoints for research-only L8 physical trials.
Persist the emitted JSON outside the transient container before continuing.
No training or model/runtime changes are performed by this utility.
"""
import argparse, base64, hashlib, json, struct
from pathlib import Path
import numpy as np

MIDS=(257,260,263,266,269,272)
F55='efd4ab9c67d339fce5b7d1957dcecb0492dbeaf8b0d3049ac9ed9554662bdbdd'
def sha(data): return hashlib.sha256(data).hexdigest()
def records(raw):
    assert raw[:12]==struct.pack('<4sII',b'C3PK',1,409)
    out=[]; p=12
    for _ in range(409):
        o,i,b,n=struct.unpack_from('<IIII',raw,p)
        assert i%8==0 and 1<=b<=5 and n==(o*(i//8)*b+7)//8
        start=p+16; cent=start+n; scale=cent+(1<<b)*16; end=scale+o*2
        out.append((o,i,b,start,cent,scale,end)); p=end
    assert p==len(raw) and sum(r[0]*r[1] for r in out)==133693440
    return out

def pack(parent,trial):
    assert sha(parent)==F55 and len(parent)==len(trial)
    rec=records(parent); rebuilt=bytearray(parent); fields=[]
    for i in MIDS:
        _,_,_,start,cent,scale,end=rec[i]
        assert parent[start:cent]==trial[start:cent]
        blob=trial[cent:end]; assert np.isfinite(np.frombuffer(blob,'<f2')).all()
        rebuilt[cent:end]=blob
        fields.append({'id':i,'fields_b64':base64.b64encode(blob).decode('ascii')})
    assert bytes(rebuilt)==trial, 'change outside permitted physical fields'
    return {'schema':1,'parent_sha':F55,'trial_sha':sha(trial),'bank_bytes':len(trial),'fields':fields}

def restore(parent,doc):
    assert sha(parent)==doc['parent_sha']==F55 and doc['schema']==1
    assert len(parent)==doc['bank_bytes'] and tuple(r['id'] for r in doc['fields'])==MIDS
    rec=records(parent); rebuilt=bytearray(parent)
    for row in doc['fields']:
        _,_,_,_,cent,_,end=rec[row['id']]
        blob=base64.b64decode(row['fields_b64'],validate=True)
        assert len(blob)==end-cent and np.isfinite(np.frombuffer(blob,'<f2')).all()
        rebuilt[cent:end]=blob
    assert sha(rebuilt)==doc['trial_sha']
    return bytes(rebuilt)

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['pack','restore','test']); p.add_argument('parent',type=Path); p.add_argument('other',type=Path,nargs='?'); p.add_argument('output',type=Path,nargs='?'); a=p.parse_args(); parent=a.parent.read_bytes()
    if a.mode=='pack':
        trial=a.other.read_bytes(); doc=pack(parent,trial)
        assert restore(parent,doc)==trial
        a.output.write_text(json.dumps(doc,separators=(',',':'))+'\n')
    elif a.mode=='restore':
        trial=restore(parent,json.loads(a.other.read_text())); a.output.write_bytes(trial)
    else:
        rec=records(parent); trial=bytearray(parent)
        for i in MIDS:
            _,_,_,_,cent,_,_=rec[i]; v=np.frombuffer(parent[cent:cent+2],'<f2')[0]
            trial[cent:cent+2]=np.nextafter(v,np.float16(np.inf),dtype=np.float16).tobytes()
        doc=pack(parent,bytes(trial)); assert restore(parent,doc)==bytes(trial)
        bad=bytearray(trial); bad[rec[0][3]]^=1
        try: pack(parent,bytes(bad))
        except AssertionError: pass
        else: raise AssertionError('outside-scope change not rejected')
        doc['trial_sha']='0'*64
        try: restore(parent,doc)
        except AssertionError: pass
        else: raise AssertionError('wrong hash not rejected')
        print(json.dumps({'test':'synthetic checkpoint roundtrip only','physical_fields':sum((rec[i][6]-rec[i][4])//2 for i in MIDS),'serialized_json_bytes':len(json.dumps(doc,separators=(',',':'))),'roundtrip':True,'scope_reject':True,'sha_reject':True,'parent_sha':sha(parent)}))
if __name__=='__main__': main()
