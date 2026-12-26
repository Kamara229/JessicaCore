"""Decisions are restricted to these measured slices. Never change baseline weights."""
def improvement39(codec):
    m,b=codec['c3'],codec['better']
    return bool(b['bpp']<=.55 and m['measured_experts']==b['measured_experts']==60 and
                b['joint']['n']==m['joint']['n'] and b['joint']['n']>0 and
                b['joint']['mean']<m['joint']['mean'] and b['joint']['p95']<=m['joint']['p95']
                and b['weights']['mean']<m['weights']['mean'])

def run_study39(bank,codec,archive,allow):
    end=deadline-495
    def cap(part):
        now=time.monotonic()
        return now+max(0,end-now)*part
    def paired(name,base,other,tasks):
        result=compare39(name,base,other,tasks)
        r['comparisons'].append(result)
        emit('k39_comparison',**result)
        return result
    rows=bank[phase]
    gain=improvement39(codec)
    decision=dict(local_improvement=gain,allow_expansion=False,expanded=False,model_replaced=False)
    if phase=='diagnose':
        # Original PLE. Distinguish the exact K37 reconstruction from the new one.
        base=run39('base',rows,cap(.29))
        raw=run39('c3',rows,cap(.50),slices=root/'c3')
        a=paired('C3 replay',base,raw,rows)
        alt=run39('better',rows,end,slices=root/'better')
        b=paired('M39S isolated',base,alt,rows)
        solved={x['id'] for x in raw['rows'] if x['complete'] and x['correct']}
        missing=['k37-composition-11','k37-composition-12']
        decision.update(missing_retested=all(t not in a['missing'] for t in missing),
                        missing_solved=sum(t in solved for t in missing),
                        isolated_pass=b['passed'] and gain,original_c3_pass=a['passed'])
        r['quality_passed']=decision['isolated_pass']
    elif phase=='combine':
        # Keep C3 as the paired reference. M39S cannot enable expansion if it failed isolation.
        base=run39('ple26',rows,cap(.35),archive=archive)
        new=run39('joint',rows,cap(.75),archive=archive,slices=root/'better')
        b=paired('PLE26 plus M39S',base,new,rows)
        core=rows[:7]
        plain=run39('plain',core,end,archive=archive,slices=root/'c3')
        a=paired('PLE26 plus original C3',base,plain,core)
        isolated=prior39['decision']['isolated_pass']
        decision.update(allow_expansion=bool(isolated and gain and b['passed']),
                        isolated_pass=isolated,joint_pass=b['passed'],plain_pass=a['passed'])
        r['quality_passed']=decision['allow_expansion']
    else:
        # If the previous gate is closed, use the time for diagnostics on 60 only.
        assert allow==prior39['decision']['allow_expansion']
        expanded=codec.get('expanded',{})
        widened=bool(allow and gain and expanded.get('experts')==120 and
                     expanded['measured_experts']==120 and expanded['bpp']<=.55 and
                     expanded['joint']['mean']<codec['c3']['joint']['mean'])
        label='expanded' if widened else 'joint'
        path=root/('expanded' if widened else 'better')
        base=run39('ple26',rows,cap(.34),archive=archive)
        alt=run39(label,rows,end,archive=archive,slices=path)
        main=paired('four skills',base,alt,rows)
        decision.update(expanded=widened,expansion_permitted=allow,skills_pass=main['passed'],
                        expert_count=120 if widened else 60)
        extra=bank['extra']
        if end-time.monotonic()>550:
            ref=run39('ple26',extra,cap(.37),archive=archive)
            old=run39(label,extra,end,archive=archive,slices=path)
            checks=paired('additional programming',ref,old,extra)
            decision['additional_pass']=checks['passed']
        r['quality_passed']=bool(main['passed'] and decision.get('additional_pass') and widened)
    r['decision']=decision
    emit('k39_decision',**decision)
