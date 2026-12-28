            for label in ('base','reuse','packed'):
                # Same original weights, PLE decoder, prompts and router for every arm.
                # Leave time for a full read-only SHA-256 pass and session cleanup.
                available=budget(720)
                until=deadline-720
                if label in ('base','reuse'):
                    until=min(until,time.monotonic()+available*(.35 if label=='base' else .47))
                emit('ram_prepare',label=label,advice=reuse_reset(),available_s=available)
                try:
                    arm=reuse_arm(label,until,suite)
                    if not arm['runtime_ok']:
                        raise ValueError('missing packed kernel, memory or routing evidence for '+label)
                except Exception as problem:
                    err(label,problem)
                    emit('ram_incomplete',label=label,kind=type(problem).__name__)
                    r['checkpoint']['incomplete']=label
                    emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
                    break
                if label=='base':
                    base=arm
                    r['checkpoint']['base']=[dict(id=x['id'],tokens=x['tokens'],answer_sha256=x['answer_sha256'],
                                                finish=x['finish']) for x in base['rows']]
                else:
                    comparison=compare_reuse(base,arm,suite)
                    r['comparisons'][label]=comparison
                    r['checkpoint']['comparisons'][label]=comparison
                    emit('ram_comparison',label=label,**{k:v for k,v in comparison.items() if k!='query_delta'})
                r['checkpoint'].setdefault('evidence',{})[label]=arm['witness']
                emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
        finally:
            ram_stop()
            r['shards_ok']=check37()
        both=r['comparisons']
        r['verified']=bool(r['shards_ok'] and not r['errors'] and len(both)==2
                           and all(v['technical'] for v in both.values()))
        r['quality_passed']=bool(r['verified'] and all(v['quality_passed'] for v in both.values()))
        r['qualifying_arms']=[k for k,v in both.items() if r['verified'] and v['goal_met']]
        r['goal_met']=bool(r['qualifying_arms'])
