            r['setup_peak_cgroup_bytes']=io_session['peak_bytes'] or None
            for label in ('packed','pool','adaptive'):
                # Same original weights, PLE decoder, prompts and router for every arm.
                # Leave time for a full read-only SHA-256 pass and session cleanup.
                available=budget(720)
                until=deadline-720
                if label in ('packed','pool'):
                    until=min(until,time.monotonic()+available*(.30 if label=='packed' else .50))
                advice=io_reset()
                r.setdefault('reset',{})[label]=advice
                emit('ram_prepare',label=label,advice=advice,available_s=available)
                try:
                    arm=io_arm(label,until,suite)
                    if not arm['runtime_ok']:
                        raise ValueError('missing packed kernel, memory or routing evidence for '+label)
                except Exception as problem:
                    err(label,problem)
                    emit('ram_incomplete',label=label,kind=type(problem).__name__)
                    r['checkpoint']['incomplete']=label
                    emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
                    if label=='pool' and enough(3000) and (ram_server is None or ram_server.poll() is not None):
                        continue
                    break
                if label=='packed':
                    base=arm
                    r['checkpoint']['control']=[dict(id=x['id'],tokens=x['tokens'],answer_sha256=x['answer_sha256'],
                                                finish=x['finish']) for x in base['rows']]
                else:
                    comparison=io_compare(base,arm,suite)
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
