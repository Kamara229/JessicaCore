"""Shared native routed runtime source staging, standard-library only."""
import shutil
from pathlib import Path
SOURCES=('native_text_main.c','native_architecture.c','native_core.c','native_bank.c','packed_kernel.c',
 'native_tunnel.c','native_adapters.c','native_legacy.c','native_nra_project.c','native_nra_graph.c',
 'native_nra_structured.c','native_npa.c','native_nra_joint.c','native_nra_onpath.c','native_vocab.c',
 'native_language_head.c','native_copy_head.c','native_tokenizer.c','native_prefix_cache.c','native_upper_cache.c')

def replace_once(path,a,b):
    s=path.read_text();assert s.count(a)==1,(path,a)
    path.write_text(s.replace(a,b))


def patch_base_routes(scratch):
    replace_once(scratch/'native_tunnel.h','float encoder[GT_RANK*H],decoder[H*GT_RANK],gates[NL],mix_logits[NL];',
                 'float encoder[GT_RANK*H],decoder[H*GT_RANK],gates[NL],mix_logits[NL]; unsigned char routes[88]; unsigned char route_shift;')
    replace_once(scratch/'native_architecture.c','#include "native_architecture.h"','#include "native_architecture.h"\n#include "native_route_plan.h"')
    replace_once(scratch/'native_architecture.c','load_exact(gt,&r->tunnel,sizeof r->tunnel)','route_load(gt,&r->tunnel)')
    p=scratch/'native_tunnel.c'
    replace_once(p,'#include "native_tunnel.h"','#include "native_tunnel.h"\n#include "native_route_plan.h"')
    replace_once(p,'float mu=0,var=0,norm[H];','float mu=0,var=0,norm[H],prev[GT_RANK];\n        for(unsigned r=0;r<GT_RANK;r++)prev[r]=z[r];')
    replace_once(p,'z[r]=layer?mix*z[r]+(1.f-mix)*enc:enc;',
       '''if(!layer)z[r]=enc;
        else {
            float base=mix*prev[r]+(1.f-mix)*enc,target=base;
            unsigned mode=route_at(p,layer,r);
            switch(mode){
                case 1:target=enc;break;
                case 2:target=prev[r];break;
                case 3:target=mix*prev[(r+1)%GT_RANK]+(1.f-mix)*enc;break;
            }
            z[r]=!mode?base:(p->route_shift?base+ldexpf(target-base,-(int)p->route_shift):target);
        }''')
    p=scratch/'native_text_main.c'
    replace_once(p,'int contextual=!strcmp(argv[12],"context");',
                 'int audit_context=!strcmp(argv[12],"context_scores");\n    int contextual=audit_context||!strcmp(argv[12],"context");')
    replace_once(p,'if(feature&&(r->language.count||r->copy.data))return 9;',
                 'if(feature&&!audit_context&&(r->language.count||r->copy.data))return 9;\n    if(audit_context&&(!r->language.count||!r->copy.data))return 9;')

def stage_sources(scratch):
    scratch.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent
    for p in root.glob('*.h'):shutil.copy2(p,scratch/p.name)
    for n in SOURCES:shutil.copy2(root/n,scratch/n)
    patch_base_routes(scratch)
