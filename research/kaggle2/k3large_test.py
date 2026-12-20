import ast,json,random,re,math,hashlib,tempfile
from pathlib import Path
p=Path(__file__).parent
src=(p/"k3large_stage.py").read_text()
tree=ast.parse(src)
ns=dict(random=random,re=re,math=math,hashlib=hashlib)
for node in tree.body:
    if isinstance(node,ast.FunctionDef):
        exec(compile(ast.Module(body=[node],type_ignores=[]),"test","exec"),ns)
cal=ns["tasks"]("cal",12);final=ns["tasks"]("final",24)
assert len(cal)==12 and len(final)==24 and not set(t["id"] for t in cal)&set(t["id"] for t in final)
assert ns["grade"]("Answer: 42","42") and not ns["grade"]("43","42")
z=[{"token":"x","top":[{"token":"x","logprob":-0.1}]}]
assert ns["log_agreement"](z,z)==[0.]
assert len(json.loads((p/"k3large_atomic_inventory.json").read_text())["tensors"])==165
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);q=root/"src/models/qwen4exp.cpp";q.parent.mkdir(parents=True)
    q.write_text('ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {\n build_moe_ffn(cur, n_expert, n_expert_used, 0);\n cb(moe_out, "ffn_moe_out", il);\n}')
    ns["patch_runtime"](root)
    assert 'n_expert, kamara_n_used,' in q.read_text() and 'KAMARA_ROUTER_ACTIVE' in q.read_text()
print("K3-004 static checks passed")
