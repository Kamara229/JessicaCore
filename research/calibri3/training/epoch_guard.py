"""TRAIN-only epoch transaction: no inheritance of rejected physical states."""
MODES=("sequential","parallel")
def correct_ids(records,mode):
    return {r["q"] for r in records if r["mode"]==mode and r["answer"]==r["expected"] and r["ids"][-1]==2}

def compare(before,after,old_records,new_records,bpp,physical):
    stats={}
    for m in MODES:
        old=correct_ids(old_records["train"],m);new=correct_ids(new_records["train"],m)
        assert len(old)==before["train"][m]["exact_EOS"]
        assert len(new)==after["train"][m]["exact_EOS"]
        stats[m]={"old_correct":len(old),"new_correct":len(new),
                  "retained":len(old&new),"lost":len(old-new),"gained":len(new-old),
                  "lost_prompts":sorted(old-new)}
    gates={"protected_replay":all(after["replay"][m]["exact_EOS"]==32 for m in MODES),
           "nondecreasing_train":all(stats[m]["new_correct"]>=stats[m]["old_correct"] for m in MODES),
           "EOS":all(after["train"][m]["EOS"]==512 for m in MODES),
           "bpp":bpp<=.7,"physical_alignment":bool(physical)}
    return {"gates":gates,"per_mode":stats,"continue":all(gates.values())}
