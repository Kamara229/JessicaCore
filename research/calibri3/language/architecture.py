"""Preparation entrypoint. Corpus and synthetic scheduler checks only."""
import json
from .corpus import corpus
from .token_plan import self_test

def main():
    splits=corpus();self_test()
    print(json.dumps({"stage":"LANGUAGE_PILOT_PREPARATION","train":len(splits["TRAIN"]),
                      "dev":len(splits["DEV"]),"train_facts":32,"dev_facts":16,
                      "target_overlap":False,"scheduler_synthetic":True,
                      "physical_tokenizer_verified":False,"training_steps":0,
                      "candidate_accepted":False,"output_gate":0},ensure_ascii=False))

if __name__=="__main__":main()
