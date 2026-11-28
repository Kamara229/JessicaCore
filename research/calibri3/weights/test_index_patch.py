import torch,hashlib
from .index_patch import encode_patch,apply_patch,HEADER,ENTRY

def run():
    torch.manual_seed(19)
    parent=hashlib.sha256(b'synthetic parent').hexdigest()
    a=torch.randint(8,(320,40));b=a.clone()
    ix=torch.randperm(a.numel())[:64];b.view(-1)[ix]=(b.view(-1)[ix]+1)%8
    packet=encode_patch(parent,a,b,8)
    assert torch.equal(apply_patch(packet,parent,a,8),b)
    assert encode_patch(parent,a,b,8)==packet
    assert len(packet)==HEADER.size+64*ENTRY.size+32
    bad=bytearray(packet);bad[-1]^=1
    wrong=a.clone();wrong[0,0]=(wrong[0,0]+1)%8
    rejected=0
    for p,h,x,k in [(bytes(bad),parent,a,8),(packet,'00'*32,a,8),(packet,parent,wrong,8),(packet,parent,a,16),(packet[:-1],parent,a,8)]:
        try:apply_patch(p,h,x,k)
        except AssertionError:rejected+=1
        else:raise AssertionError('invalid patch accepted')
    assert rejected==5
    print({'edits':64,'patch_bytes':len(packet),'entry_bytes':ENTRY.size,'exact_reload':True,'rejected_invalid':rejected})
if __name__=='__main__':run()
