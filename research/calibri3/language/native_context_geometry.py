"""Conflict geometry before and after centering using TRAIN means only."""
import numpy as np

def geometry(rows,vectors):
    train=np.array([r["split"]=="TRAIN" for r in rows])
    result={}
    for name,v in vectors.items():
        result[name]={}
        for mode,x in (("raw",v),("train_centered",v-v[train].mean(0))):
            x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
            sim=np.clip(x@x.T,-1,1)
            splits={}
            for split in ("TRAIN","COMPOSE","PARAPHRASE","REORDER"):
                chosen=[i for i,r in enumerate(rows) if r["split"]==split]
                scores={}
                for target in ("object","position"):
                    conflict=[];same=[];gap=[];correct=0
                    for i in chosen:
                        a=[j for j in np.flatnonzero(train) if j!=i and rows[j][target]==rows[i][target]]
                        b=[j for j in np.flatnonzero(train) if j!=i and rows[j][target]!=rows[i][target]]
                        assert a and b
                        p=float(sim[i,a].max());q=float(sim[i,b].max())
                        same.append(p);conflict.append(q);gap.append(p-q);correct+=int(p>q)
                    scores[target]={"n":len(chosen),"nearest_correct":correct,
                        "conflict_cos_median":float(np.median(conflict)),
                        "conflict_cos_ge_9999":sum(int(c>=.9999) for c in conflict),
                        "same_cos_median":float(np.median(same)),"median_gap":float(np.median(gap))}
                splits[split]=scores
            result[name][mode]=splits
    return result
