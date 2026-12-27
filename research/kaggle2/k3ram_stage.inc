        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        r.update(arms=[],comparisons={},full_model_packed=False,promotion=False,
                 goal_met=False,quality_passed=False,adapter=False)
        emit('ram_inventory',groups=groups,cpu_only=r['cpu_only'])
        seed=inputs['seed']
        book=np.frombuffer(base64.b64decode(seed['book_b64'],validate=True),'<f2').reshape(32,4)
        shard=md/entries[2].rfilename
        ram_server=None
        suite=ram_suite()
        r['suite_sha256']=hashlib.sha256(json.dumps(suite,sort_keys=True).encode()).hexdigest()
        try:
            archive,ple=ple37(root,shard,GGUFReader(str(shard)),book,True)
            assert ple['full'] and ple['bytes']==8320040728 and ple['sha256']=='a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061'
            assert ple['k36_sha256']==seed['archive_sha256']
            r['ple_sha256']=ple['sha256']
            r['checkpoint']=dict(phase=phase,ple_sha256=ple['sha256'],suite=r['suite_sha256'],comparisons={})
            emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
            gc.collect()
            for label in ('base','trim','fast'):
                # Budget for original shard re-hashing, upload and clean shutdown.
                available=budget(600)
                if label=='fast' and available < max(1200,base['elapsed_s']*1.30):
                    emit('ram_optional_skipped',reason='budget')
                    break
                emit('ram_prepare',label=label,advice=ram_reset(),available_s=available)
                until=deadline-600
                if label=='base':
                    until=min(until,time.monotonic()+available*.49)
                try:
                    arm=ram_arm(label,until,suite)
                except Exception as problem:
                    err(label,problem)
                    emit('ram_incomplete',label=label,kind=type(problem).__name__)
                    if label=='base':
                        raise
                    continue
                if label=='base':
                    base=arm
                    assert base['runtime_ok']
                else:
                    comparison=ram_compare(base,arm,suite)
                    r['comparisons'][label]=comparison
                    emit('ram_comparison',label=label,**comparison)
                    r['checkpoint']['comparisons'][label]=comparison
                    emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
        finally:
            ram_stop()
            r['shards_ok']=check37()
        primary=r['comparisons'].get('trim',{})
        r['verified']=bool(r['shards_ok'] and primary.get('technical') and not r['errors'])
        r['quality_passed']=bool(r['verified'] and primary.get('quality_passed'))
        r['goal_met']=bool(r['verified'] and primary.get('goal_met'))
except Exception as ex:
    import traceback
    r['verified']=False
    err('ram',ex)
    r['error_lines']=[(v.name,v.lineno) for v in traceback.extract_tb(ex.__traceback__)[-6:]]
    emit('ram_exception',kind=type(ex).__name__,frames=r['error_lines'])
finally:
    _stop37.set()
r['elapsed_seconds']=round(time.monotonic()-start,1)
emit('ram_end',technical=r['verified'],quality=r.get('quality_passed'),goal=r.get('goal_met'),elapsed=r['elapsed_seconds'])
