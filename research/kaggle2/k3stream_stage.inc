            stream_sample('release_setup')
            advice=io_reset()
            r['reset']={'pool':advice}
            stream_sample('server_start')
            r['setup_peak_cgroup_bytes']=io_session['peak_bytes'] or None
            available=budget(900)
            emit('ram_prepare',label='pool',advice=advice,available_s=available)
            try:
                arm=io_arm('pool',deadline-900,suite)
                r['checkpoint']['evidence']={'pool':arm['witness']}
                if not arm['runtime_ok']:
                    raise ValueError('missing packed kernel, memory or routing evidence for Pool')
            except Exception as problem:
                err('pool',problem)
                emit('ram_incomplete',label='pool',kind=type(problem).__name__)
                r['checkpoint']['incomplete']='pool'
            emit('k3cal_checkpoint',checkpoint=r['checkpoint'])
        finally:
            ram_stop()
            stream_sample('final_sha256')
            r['shards_ok']=check37()
            stream_sample('cleanup')
