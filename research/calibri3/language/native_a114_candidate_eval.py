"""A10.14: reuse the proven A10.13 layout for independent TRAIN trials.
Only evaluation is concurrent. Candidate selection and commits remain ordered.
"""
import json
from pathlib import Path
from .native_a113_parallel_proof import available_memory
from .native_experiment_parallel import capacity,ordered
from .native_text_bridge import TextRuntime
from .native_route_learning import train_values,sha

def layout(proof):
    assert proof['stage']=='A10.13' and proof['prefixes']==846
    assert proof['immutable'] and not proof['training_performed'] and not proof['candidate_accepted']
    assert proof['parallel_tested'] and proof['exact_parity']
    serial,parallel=proof['layouts']
    assert (serial['workers'],serial['threads'])==(1,2)
    assert (parallel['workers'],parallel['threads'])==(2,2)
    assert len(serial['digests'])==2 and serial['digests']==parallel['digests']
    assert proof['selected']==parallel and proof['speedup']>1
    assert proof['parent_bank_sha']=='001587374d42d979ada9cbb41f6be700f1335a7ab928449b5148f6262d3b7343'
    assert proof['trial_bank_sha']=='753ceb6007bd4c5cc52193943e6c514f8b7c120aa7653bbd4e8edeb3b75b53a8'
    cpu=capacity()
    memory=available_memory()
    workers=2 if cpu>=4 and memory>=6*1024**3 else 1
    return dict(workers=workers,threads=max(1,min(2,cpu)),cpu_budget=cpu,
                available_memory_bytes=memory,proof_speedup=proof['speedup'])

def evaluate(trials,recipe,tokenizer,head,copy,role,prefixes,samples,exe,out,tag):
    assert len(prefixes)==846 and len(samples)==1232
    proof_path=Path(out).parent.parent/'inputs'/'a113'/'A113_REPORT.json'
    chosen=layout(json.loads(proof_path.read_text()))
    frozen={p:sha(p) for p in (proof_path,recipe,tokenizer,head,copy,role,exe)}
    for trial in trials:
        assert len(trial)==8
        frozen.update({p:sha(p) for p in trial})
    assert len({p[0] for p in trials})==len(trials)
    def call(i):
        rt=TextRuntime(exe,trials[i],out,{'C3_A910_ROLE_PLAN':str(role),
            'OMP_NUM_THREADS':str(chosen['threads']),'OMP_DYNAMIC':'FALSE'})
        return train_values(rt,tag+'_eval_'+str(i),prefixes,samples,tokenizer,recipe,head,copy)
    values=ordered(call,range(len(trials)),chosen['workers'])
    assert all(sha(p)==s for p,s in frozen.items())
    return values,chosen
