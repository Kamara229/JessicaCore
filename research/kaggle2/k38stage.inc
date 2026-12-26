        assert ne==512 and nk==10 and int(meta["qwen4exp.block_count"])==48
        r.update(phase=phase,experiment="Kamara K3-008",full_model_packed=False)
        assert digest38(TASKS37)=="79d0196e1f289f75f87ef17b63168b62a25336b0e927ec8e235d135c0fc5c1f2"
        emit("k38_inventory",phase=phase,groups=groups)
        seed=inputs["seed"]
        book=np.frombuffer(base64.b64decode(seed["book_b64"],validate=True),"<f2").reshape(32,4)
        shard=md/entries[2].rfilename
        process38=None
        try:
            archive,ple=ple37(root,shard,GGUFReader(str(shard)),book,True)
            assert ple["full"] and ple["bytes"]==8320040728 and ple['sha256']=='a4f89e182f93fdd5ef30309d7ab4e0ffb11238a0bebd0c44e3b34edd7e38b061'
            r["ple_sha256"]=ple["sha256"]
            setup38()
            cycle38()
        finally:
            shutdown38()
            r['shards_ok']=check37()
        logs=(root/'serve.log').read_text(errors='replace')
        hits=re.findall(r'K37_PLE requests=(\d+) hits=(\d+) misses=(\d+)',logs)
        r['ple_counters']=hits[-1] if hits else None
        r['routing_active']='KAMARA_ROUTER_ACTIVE layer=24 k=12' in logs
        r['verified']=bool(hits and all(int(q)==int(v)>0 and int(m)==0 for q,v,m in hits)
                           and r['routing_active'] and r['shards_ok'] and r.get('results'))
except Exception as ex:
    import traceback
    r['verified']=False
    err('k38',ex)
    r['error_lines']=[(v.name,v.lineno) for v in traceback.extract_tb(ex.__traceback__)[-6:]]
    emit('k38_exception',kind=type(ex).__name__,frames=r['error_lines'])
finally:
    _stop37.set()
r['elapsed_seconds']=round(time.monotonic()-start,1)
emit('k38_end',phase=phase,verified=r['verified'],elapsed=r['elapsed_seconds'],records=len(r.get('results',[])))
