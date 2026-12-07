import torch
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

def chunk_rule(query,key,value,g,beta,chunk_size=64,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=False):
    dtype=query.dtype
    if use_qk_l2norm_in_kernel:
        query,key=l2norm(query,dim=-1),l2norm(key,dim=-1)
    query,key,value,g,beta=[x.transpose(1,2).contiguous().float() for x in (query,key,value,g,beta)]
    batch,heads,length,key_dim=key.shape
    value_dim=value.size(-1)
    pad=(-length)%chunk_size
    def chunks(x):
        return F.pad(x,(0,0,0,pad)).reshape(batch,heads,-1,chunk_size,x.size(-1))
    v_beta=chunks(value*beta.unsqueeze(-1))
    k_beta=chunks(key*beta.unsqueeze(-1))
    q,k=chunks(query*(key_dim**-.5)),chunks(key)
    g=F.pad(g,(0,pad)).reshape(batch,heads,-1,chunk_size).cumsum(-1)
    decay=(g.unsqueeze(-1)-g.unsqueeze(-2)).tril().exp().tril()
    power=(-(k_beta@k.transpose(-1,-2))*decay).tril(-1)
    transform=torch.eye(chunk_size,device=q.device)+power
    width=2
    while width<chunk_size:
        power=power@power
        transform=transform+transform@power
        width*=2
    v=transform@v_beta
    k_decay=transform@(k_beta*g.exp().unsqueeze(-1))
    state=q.new_zeros(batch,heads,key_dim,value_dim) if initial_state is None else initial_state.float()
    outputs=[]
    for i in range(q.shape[2]):
        qi,ki,vi=q[:,:,i],k[:,:,i],v[:,:,i]
        gi=g[:,:,i]
        attn=((qi@ki.transpose(-1,-2))*decay[:,:,i]).tril()
        delta=vi-k_decay[:,:,i]@state
        outputs.append((qi*gi.exp().unsqueeze(-1))@state+attn@delta)
        state=state*gi[:,:,-1,None,None].exp()+(ki*(gi[:,:,-1,None]-gi).exp().unsqueeze(-1)).transpose(-1,-2)@delta
    out=torch.cat(outputs,dim=2)[:,:,:length].transpose(1,2).contiguous().to(dtype)
    return out,state if output_final_state else None

if __name__=='__main__':
    import time
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as original
    device='mps';torch.manual_seed(3407)
    for dtype in [torch.float32,torch.bfloat16]:
        B,S,H,K,V=2,251,32,128,128
        q,k,v=[torch.randn(B,S,H,f,device=device,dtype=dtype).requires_grad_() for f in (K,K,V)]
        g=(-torch.rand(B,S,H,device=device)).requires_grad_()
        b=torch.rand(B,S,H,device=device,dtype=dtype).requires_grad_()
        args=q,k,v,g,b
        direction=torch.randn_like(v)
        def evaluate(fn):
            t=time.monotonic();z,_=fn(*args,use_qk_l2norm_in_kernel=True)
            grad=torch.autograd.grad(z,args,direction)
            if device=='mps':torch.mps.synchronize()
            return [z.detach(),*grad],time.monotonic()-t
        old,t1=evaluate(original);new,t2=evaluate(chunk_rule)
        errors=[(x.float()-y.float()).norm().item()/max(x.float().norm().item(),1e-10) for x,y in zip(old,new)]
        print(str(dtype),[round(v,8) for v in errors],round(t1,3),round(t2,3),flush=True)
