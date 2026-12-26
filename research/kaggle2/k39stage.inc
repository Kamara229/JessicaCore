        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        r.update(phase=phase,experiment="Kamara K3-009",full_model_packed=False,results=[],servers=[],
                 comparisons=[],runs=[],promotion=False,quality_passed=False)
        assert hash39(TASKS37)=="79d0196e1f289f75f87ef17b63168b62a25336b0e927ec8e235d135c0fc5c1f2"
        emit("k39_inventory",phase=phase,groups=groups)
        bank=tasks39()
        identity=dict(experts=hash39(frozen39),shards=hash39(manifest),tasks=hash39(bank),
                      runtime=commit,ple_patch=r['ple_patch_sha256'],moe_patch=r['mmid_patch_sha256'])
        if prior39:assert prior39['identity']==identity
        allow=phase=='expand' and prior39['decision']['allow_expansion']
        archive=None
        try:
            traces=collect37()
            assert set(r['activation']['blocks'])==set(_M37_BLOCKS) and r['activation']['prompts']==5
            codec=pack39(root,build,md/entries[1].rfilename,traces,frozen39,expand=allow)
            del traces
            gc.collect()
            r['codec']=codec
            signatures={k:codec[k]['manifest_sha256'] for k in ('c3','better')}
            assert codec['c3']['matches_k37'] and codec['better']['experts']==60
            if prior39:assert prior39['signatures']==signatures
            if phase!='diagnose':
                seed=inputs['seed']
                book=np.frombuffer(base64.b64decode(seed["book_b64"],validate=True),"<f2").reshape(32,4)
                shard=md/entries[2].rfilename
                archive,ple=ple37(root,shard,GGUFReader(str(shard)),book,True)
                assert ple['full'] and ple['bytes']==8320040728
                assert ple['sha256']=='a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061'
                r.update(ple_sha256=ple['sha256'],ple_bytes=ple['bytes'])
            run_study39(bank,codec,archive,allow)
            assert r['results'], 'no complete inference records'
            checked=[x for x in r['servers'] if x['observed']]
            assert checked and all(x['runtime_verified'] for x in checked), 'runtime verification failed'
        finally:
            r['shards_ok']=check37()
        r['verified']=bool(r['shards_ok'] and not r['errors'])
        r['checkpoint']=dict(identity=identity,phase=phase,signatures=signatures,
            decision=r['decision'],quality_passed=r['quality_passed'],verified=r['verified'],
            comparisons=r['comparisons'],ple_sha256=r.get('ple_sha256'))
        emit('k39_checkpoint',checkpoint=r['checkpoint'])
except Exception as ex:
    import traceback
    r['verified']=False
    err('k39',ex)
    r['error_lines']=[(v.name,v.lineno) for v in traceback.extract_tb(ex.__traceback__)[-6:]]
    emit('k39_exception',kind=type(ex).__name__,frames=r['error_lines'])
finally:
    _stop37.set()
r['elapsed_seconds']=round(time.monotonic()-start,1)
emit('k39_end',phase=phase,verified=r['verified'],elapsed=r['elapsed_seconds'],records=len(r.get('results',[])))
