"""Bounded eager attention in the pinned Llama implementation, preserving Q/K/V, RoPE, masks and cache.
No changes to historical training implementation; exact source guard."""
import ast,inspect,textwrap
from contextlib import contextmanager
from types import MethodType
import torch
from transformers.models.llama.modeling_llama import LlamaAttention

def tiled_attention(q,k,v,mask,head_dim,tile=64):
    assert not torch.is_grad_enabled() and q.ndim==k.ndim==v.ndim==4
    assert q.shape[0]==1 and q.shape[-1]==head_dim and k.shape==v.shape
    assert q.shape[1]==k.shape[1] and tile>0
    out=torch.empty_like(q)
    for start in range(0,q.shape[-2],tile):
        stop=min(start+tile,q.shape[-2])
        scores=torch.matmul(q[:,:,start:stop],k.transpose(2,3))/(head_dim**.5)
        if mask is not None:
            scores=scores+mask[:,:,start:stop,:k.shape[-2]]
        p=torch.nn.functional.softmax(scores,dim=-1,dtype=torch.float32).to(q.dtype)
        out[:,:,start:stop]=torch.matmul(p,v)
    return out

def build():
    # Preserve every other operation of the installed, pinned HF forward.
    # Abort rather than silently change behavior on an unexpected source.
    import transformers
    assert transformers.__version__=="4.46.3"
    tree=ast.parse(textwrap.dedent(inspect.getsource(LlamaAttention.forward)))
    fn=tree.body[0];assert isinstance(fn,ast.FunctionDef) and fn.name=="forward"
    def assign_name(stmt,name):
        return isinstance(stmt,ast.Assign) and any(isinstance(x,ast.Name) and x.id==name for x in stmt.targets)
    a=next(i for i,s in enumerate(fn.body) if assign_name(s,"attn_weights"))
    b=next(i for i,s in enumerate(fn.body) if i>a and assign_name(s,"attn_output"))
    original=ast.unparse(ast.Module(body=fn.body[a:b+1],type_ignores=[]))
    expected="""attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
if attention_mask is not None:
    causal_mask = attention_mask[:, :, :, :key_states.shape[-2]]
    attn_weights = attn_weights + causal_mask
attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
attn_output = torch.matmul(attn_weights, value_states)"""
    assert ast.dump(ast.parse(original),include_attributes=False)==ast.dump(ast.parse(expected),include_attributes=False),original
    new=ast.parse("""assert not output_attentions and not self.training and not torch.is_grad_enabled()
attn_output = _calibri_tiled_attention(query_states, key_states, value_states, attention_mask, self.head_dim)
attn_weights = None""").body
    fn.body[a:b+1]=new;fn.decorator_list=[]
    fn.name="_calibri_forward";ast.fix_missing_locations(tree)
    ns=dict(LlamaAttention.forward.__globals__);ns["_calibri_tiled_attention"]=tiled_attention
    exec(compile(tree,"<calibri-pinned-tiled-attention>","exec"),ns)
    return ns[fn.name]

@contextmanager
def attention_scope(model):
    forward=build()
    modules=[m for m in model.modules() if type(m) is LlamaAttention]
    assert len(modules)==48,len(modules)
    originals=[m.forward for m in modules]
    for m in modules:m.forward=MethodType(forward,m)
    try:yield
    finally:
        for m,old in zip(modules,originals):m.forward=old
