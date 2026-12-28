"""Build the private REUSE client. Importing this module starts no session."""
import k3direct_prepare
from k37prepare import replace


_PRIOR = r'''
direct_handle=owner+"/kamara-k3-direct-direct-t1-r1-52182940836"
refs.add(direct_handle)

def reuse_previous_direct(check):
    # This endpoint checks the named notebook, not the old Jupyter kernel ID.
    # Require an unambiguous success line and never parse a failure message.
    reply=cli("kernels","status",direct_handle)
    pattern=(re.escape(direct_handle)+r"""\s+has status\s+["']?(?:KernelWorkerStatus\.)?([A-Z_]+)["']?""")
    matches=[m.group(1).upper() for line in reply.stdout.splitlines()
             if (m:=re.fullmatch(pattern,line.strip(),re.I))]
    state=matches[0] if len(matches)==1 and not reply.returncode else "UNKNOWN"
    print("REUSE_PREVIOUS_DIRECT_STATUS",check,state,flush=True)
    if state not in ("COMPLETE","CANCELLED","CANCELED","CANCEL_ACKNOWLEDGED","INACTIVE"):
        sys.exit("PREVIOUS_DIRECT_STATUS_UNCONFIRMED")
'''


_CLOSE = r'''
def reuse_close_kernel(http,base,headers,kid):
    # Only the kernel returned by the single successful POST in this session.
    # Keep time for the independent Kaggle cancel in the outer finally block.
    if not isinstance(kid,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}",kid):
        return False
    end=time.monotonic()+(70 if isinstance(sys.exc_info()[1],SystemExit) else 140)
    path=base+"/api/kernels"
    def remove(seconds):
        left=end-time.monotonic()
        if left<6:
            return None
        try:
            res=http.delete(path+"/"+kid,headers=headers,timeout=(5,min(seconds,left-5)),allow_redirects=False)
            print("JUPYTER_KERNEL_DELETE_HTTP",res.status_code,flush=True)
            return res.status_code
        except Exception as exc:
            print("K3CAL_DELETE_ERROR",type(exc).__name__,flush=True)
            return None
    status=remove(60)
    if status==204:
        return True
    if status in (401,403,429):
        return False
    # A retry is allowed only after a transient error and a fresh list that
    # positively identifies our own kernel. A generic 404 is not proof.
    retry=status is None or status in (408,500,502,503,504)
    for delay in (2,5,10,15,20):
        if end-time.monotonic()<delay+6:
            break
        time.sleep(delay)
        try:
            res=http.get(path,headers=headers,timeout=(3,min(7,max(1,end-time.monotonic()-3))),
                         allow_redirects=False)
            print("K3CAL_CLOSURE_CHECK_HTTP",res.status_code,flush=True)
            if res.status_code in (401,403,429):
                break
            if res.status_code!=200:
                continue
            records=res.json()
            if not isinstance(records,list) or not all(
                    isinstance(item,dict) and isinstance(item.get("id"),str) and
                    re.fullmatch(r"[A-Za-z0-9_-]{1,100}",item["id"]) for item in records):
                continue
            ids_seen=[item["id"] for item in records]
            if len(set(ids_seen))!=len(ids_seen):
                continue
            if kid not in ids_seen:
                return True
            if retry:
                retry=False
                status=remove(30)
                if status==204:
                    return True
                if status in (401,403,429):
                    break
        except Exception as exc:
            print("K3CAL_CLOSURE_QUERY_ERROR",type(exc).__name__,flush=True)
    return False

'''


def transport():
    s = replace(k3direct_prepare.transport(), 'slug="kamara-k3-direct-"', 'slug="kamara-k3-reuse-"')
    s = replace(s, 'refs.add(ram_handle)', 'refs.add(ram_handle)\n' + _PRIOR)
    # Audit the direct notebook alongside every other owned notebook, then
    # read it again after the audit before saving anything or starting a CPU.
    s = replace(s, '    st=cli("kernels","status",ref)', '''    if ref==direct_handle:
        reuse_previous_direct(1)
        continue
    st=cli("kernels","status",ref)''')
    s = replace(s, 'print("OWNED_BATCH_QUEUE_CLEAR",flush=True)', '''time.sleep(2)
reuse_previous_direct(2)
print("OWNED_BATCH_QUEUE_CLEAR",flush=True)''')
    s = replace(s, 'def execute_probe(candidates):', _CLOSE + 'def execute_probe(candidates):')
    start = s.index('        if kid:\n            confirmed=False')
    end = s.index('        http.close()', start)
    s = s[:start]+'''        if kid:
            confirmed=reuse_close_kernel(http,base,headers,kid)
            print("K3CAL_KERNEL_CLOSED" if confirmed else "JUPYTER_KERNEL_DELETE_UNCONFIRMED",flush=True)
'''+s[end:]
    if s.count('create_kernel_session(req)')!=1 or s.count('http.post(')!=1:
        raise ValueError('expected one private CPU session and one Jupyter kernel')
    compile(s, 'k3reuse_session', 'exec')
    return s
