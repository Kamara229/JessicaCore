import ast,json
from pathlib import Path
s=Path("k3b_remote.py").read_text()
tree=ast.parse(s)
names={"norm","grade","extract","task","tasks","prompt_ids"}
ns={"re":__import__("re")}
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),"test","exec"),ns)
train,test=ns["tasks"]()
assert len(train)==500 and len(test)==30
assert not {x["id"] for x in train}&{x["id"] for x in test}
assert not {x["prompt"] for x in train}&{x["prompt"] for x in test}
assert ns["extract"]("Reasoning\nAnswer: **42**","42")=="42"
assert ns["extract"]("The answer is unknown.","42") is None
assert ns["extract"]("Reasoning\n\\boxed{42}","42")=="42"
class Tensor:
    ndim=2;shape=(1,3)
class Torch:
    @staticmethod
    def is_tensor(x):return isinstance(x,Tensor)
class Tok:
    def apply_chat_template(self,*a,**kw):return {"input_ids":Tensor()}
assert isinstance(ns["prompt_ids"](Tok(),Torch(),"test"),Tensor)
seed=json.loads(Path("k3b_seed.json").read_text());assert len(seed["dataset"])==18 and len(seed["heldout"])==12
assert all(x.get("source") and x.get("answer") for x in seed["dataset"])
print("PASS: tokenizer BatchEncoding, disjoint datasets, answer parsing, recovery provenance")
