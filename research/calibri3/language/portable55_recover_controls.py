"""Recover the exact three archived H55 control components offline.
Usage: python portable55_recover_controls.py PORTABLE_DIRECTORY H55_REPORT_ZIP OUT
Does not recover the core bank, train, or accept a candidate.
"""
import argparse,hashlib,json,struct,zipfile
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('h55',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();root=a.root;out=a.out
    m=json.loads((root/'manifest.json').read_text())
    assert m['stage']=='A11.55-portable' and not m['dev_scored'] and not m['exam_accessed']
    assert all(sha(root/n)==h for n,h in m['sha256'].items())
    assert sha(root/'BANK.c3pk')=='efd4ab9c67d339fce5b7d1957dcecb0492dbeaf8b0d3049ac9ed9554662bdbdd'
    with zipfile.ZipFile(a.h55) as z:r=json.loads(z.read('REPORT.json'))
    assert r['stage']=='A11.55h' and r['immutable'] and not r['dev_scored'] and not r['exam_accessed']
    t=next(t for t in r['arms']['core_only']['trials'] if t['step']==.3)
    rep=next(t for t in t['repairs'] if t['radius']==.02)
    assert t['bank_sha']=='2d273a59965580ae5a77d99a452bc0c2c4aa8a33f8572481baeb8aa0a2f187b0'
    expected={'2':'c619027ed6d574f83a1f58da3b1f2f7da94c142543d9fc5e36cd86e0dc21e420','6':'74a4580f0c76a75067ce7349573623fa9164dfda8f84d5581d027b089607ad03','7':'a4087051ae546c0a53399e4ad463243fb6082f9790cf786dd2f0fcfd27bd6e5e'}
    assert rep['component_shas']==expected
    assert len(rep['delta'])==27
    controls=[(2,(20480+l)*4) for l in range(12)]+[(2,(20492+l)*4) for l in range(1,12)]+[(6,(root/'NRA_JOINT.bin').stat().st_size-12+4*j) for j in range(3)]+[(7,0)]
    assert len(controls)==27 and root.resolve()!=out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    report={'stage':'H55-control-recovery','source_run':47778315868,'parent':'F55','verified_parent_files':len(m['sha256']),'core_expected_sha':t['bank_sha'],'core_recovered':False,'candidate_accepted':False,'components':{}}
    for idx in (2,6,7):
        name=m['plan_names'][idx];old=(root/name).read_bytes();buf=bytearray(old);allowed=set()
        for (i,off),d in zip(controls,rep['delta']):
            if i!=idx:continue
            v,=struct.unpack_from('<f',buf,off)
            struct.pack_into('<f',buf,off,v+d);allowed.update(range(off,off+4))
        path=out/name;path.write_bytes(buf)
        actual=sha(path);assert actual==expected[str(idx)]
        diff=[i for i,(a,b) in enumerate(zip(old,buf)) if a!=b];assert set(diff)<=allowed
        report['components'][name]={'sha256':actual,'bytes':len(buf),'changed_bytes':len(diff),'exact_match':True}
    assert all(sha(root/n)==h for n,h in m['sha256'].items())
    (out/'REPORT.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
