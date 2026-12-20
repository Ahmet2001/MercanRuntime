"""Native BF16 baseline: original trained BPE Transformer with learned positions."""
from typing import Tuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from model import rms
class PlainLayer(nn.Module):
    def __init__(self,s,p,d,heads,precision):
        super().__init__()
        self.d=d
        self.heads=heads
        self.hd=d//heads
        for k,v in {"n1":"n1.weight","n2":"n2.weight","qkv":"qkv.weight","o":"o.weight","f1":"ff.0.weight","b1":"ff.0.bias","f2":"ff.2.weight","b2":"ff.2.bias"}.items():
            self.register_buffer(k,s[p+v].float().contiguous() if k.startswith("n") else s[p+v].to(precision).contiguous())
    def forward(self,x:Tensor,keys:Tensor,values:Tensor,pos:int)->Tensor:
        n=x.size(1)
        z=F.linear(rms(x,self.n1).to(self.qkv.dtype),self.qkv).reshape(1,n,3,self.heads,self.hd).permute(2,0,3,1,4)
        q,k,v=z[0],z[1],z[2]
        keys[:,:,pos:pos+n].copy_(k)
        values[:,:,pos:pos+n].copy_(v)
        end=pos+n
        # Single new token can see all occupied K/V; prefill is causal.
        a=F.scaled_dot_product_attention(q,keys[:,:,:end],values[:,:,:end],dropout_p=0.,is_causal=pos==0)
        x=x+F.linear(a.transpose(1,2).reshape(1,n,self.d),self.o)
        return x+F.linear(F.gelu(F.linear(rms(x,self.n2).to(self.f1.dtype),self.f1,self.b1)),self.f2,self.b2)


class Transformer(nn.Module):
    def __init__(self,s,config,precision=torch.bfloat16):
        super().__init__()
        self.d,self.layers,self.heads,self.ff=map(int,config)
        self.hd=self.d//self.heads
        self.blocks=nn.ModuleList([PlainLayer(s,f"backbone.blocks.{i}.",self.d,self.heads,precision) for i in range(self.layers)])
        self.register_buffer("lex",s["lexical.weight"].float().contiguous())
        self.register_buffer("lex_out",self.lex[3:].to(precision).contiguous())
        self.register_buffer("pos",s["backbone.pos.weight"].float().contiguous())
        self.register_buffer("bn",s["backbone.norm.weight"].float().contiguous())
    @torch.jit.export
    def cache(self,capacity:int)->Tuple[Tensor,Tensor]:
        if capacity<=0 or capacity>self.pos.size(0):raise RuntimeError("Invalid cache capacity")
        k=self.lex_out.new_empty([self.layers,1,self.heads,capacity,self.hd])
        return k,torch.empty_like(k)
    @torch.jit.export
    def singleton(self,ids:Tensor)->Tensor:
        return self.lex[ids].reshape(1,-1,self.d)
    def forward(self,x:Tensor,k:Tensor,v:Tensor,pos:int)->Tensor:
        n=x.size(1)
        if pos<0 or pos+n>k.size(3) or (pos>0 and n!=1):raise RuntimeError("Cache bounds")
        x=x+self.pos[pos:pos+n]
        for i,block in enumerate(self.blocks):
            x=block(x,k[i],v[i],pos)
        return rms(x,self.bn)
    @torch.jit.export
    def first_logits(self,h:Tensor)->Tensor:
        return F.linear(h.reshape(1,-1).to(self.lex_out.dtype),self.lex_out)
    @torch.jit.export
    def predict(self,h:Tensor,temp:float,topk:int)->Tuple[Tensor,Tensor]:
        z=self.first_logits(h)
        if temp<=0.:r=z.argmax(-1)+3
        else:
            vals,ids=z.float().topk(min(topk,z.size(-1)),-1)
            r=ids.gather(-1,torch.multinomial((vals/temp).softmax(-1),1)).squeeze(-1)+3
        return r,r.new_empty((0,))
