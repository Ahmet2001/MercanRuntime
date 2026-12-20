"""Gulec vMTP root-conditioned inference tensor program (TorchScript/LibTorch).
No training imports, optimizer, ground truth, or re-encoding of generated programs.
"""
import math
from typing import Dict, List, Tuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F

def rms(x:Tensor,w:Tensor,eps:float=1.1920928955078125e-7)->Tensor:
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*w

class Layer(nn.Module):
    def __init__(self,s,p,d,heads,precision):
        super().__init__()
        self.d=d
        self.heads=heads
        self.hd=d//heads
        for k,v in {"n1":"n1.weight","n2":"n2.weight","qkv":"qkv.weight","o":"o.weight","f1":"ff.0.weight","b1":"ff.0.bias","f2":"ff.2.weight","b2":"ff.2.bias"}.items():
            self.register_buffer(k,s[p+v].float().contiguous() if k.startswith("n") else s[p+v].to(precision).contiguous())
    def forward(self,x:Tensor,cos:Tensor,sin:Tensor,keys:Tensor,values:Tensor,pos:int)->Tensor:
        n=x.size(1)
        z=F.linear(rms(x,self.n1).to(self.qkv.dtype),self.qkv).reshape(1,n,3,self.heads,self.hd).permute(2,0,3,1,4)
        q,k,v=z[0],z[1],z[2]
        q1,q2=q.chunk(2,-1);k1,k2=k.chunk(2,-1)
        q=torch.cat((q1*cos-q2*sin,q2*cos+q1*sin),-1).to(q.dtype)
        k=torch.cat((k1*cos-k2*sin,k2*cos+k1*sin),-1).to(k.dtype)
        keys[:,:,pos:pos+n].copy_(k)
        values[:,:,pos:pos+n].copy_(v)
        end=pos+n
        # Single new token can see all occupied K/V; prefill is causal.
        a=F.scaled_dot_product_attention(q,keys[:,:,:end],values[:,:,:end],dropout_p=0.,is_causal=pos==0)
        x=x+F.linear(a.transpose(1,2).reshape(1,n,self.d),self.o)
        return x+F.linear(F.gelu(F.linear(rms(x,self.n2).to(self.f1.dtype),self.f1,self.b1)),self.f2,self.b2)

class LocalSlots(nn.Module):
    def __init__(self,s,p,precision,morph=False):
        super().__init__()
        for k,v in {"c":"c.weight","cb":"c.bias","p":"p.weight","l":"l.weight","o":"out.weight","ob":"out.bias"}.items():
            self.register_buffer(k,s[p+v].to(precision).contiguous())
        self.register_buffer("fast_bias",(s[p+"c.bias"].float()+s[p+"fast_bias"].float()).to(precision) if morph else self.cb.clone())
        self.is_morph=morph
        self.register_buffer("freq",torch.exp(-math.log(10000.)*torch.arange(0,32,2,dtype=torch.float32)/32))
    def features(self,p:Tensor)->Tensor:
        v=p.float().unsqueeze(-1)*self.freq
        return torch.cat((v.sin(),v.cos()),-1).to(self.c.dtype)
    def forward(self,h:Tensor,n:int)->Tensor:
        # for roots slot 0 is predicted by tied lexical projection
        if self.is_morph and n==1:
            return F.linear(F.silu(F.linear(h.to(self.c.dtype),self.c,self.fast_bias)),self.o,self.ob)
        start=0 if self.is_morph else 1
        pos=torch.arange(start,n,device=h.device)
        length=torch.full_like(pos,n)
        z=F.linear(h.to(self.c.dtype).expand(n-start,-1),self.c,self.cb)+F.linear(self.features(pos),self.p)+F.linear(self.features(length),self.l)
        return F.linear(F.silu(z),self.o,self.ob)

class Gulec(nn.Module):
    def __init__(self,s,config,precision=torch.bfloat16,max_context=4096):
        super().__init__()
        self.d,self.layers,self.heads,self.ff=map(int,config)
        self.hd=self.d//self.heads
        self.max_context=max_context
        self.blocks=nn.ModuleList([Layer(s,f"backbone.blocks.{i}.",self.d,self.heads,precision) for i in range(self.layers)])
        for k,v in {"lex":"compiler.lexical.weight","morph":"compiler.S.emb.weight","space":"compiler.space_embedding","rn":"compiler.C.norm.weight","on":"compiler.T.norm.weight","bn":"backbone.norm.weight","dn":"decoder.norm.weight"}.items():
            self.register_buffer(k,s[v].float().contiguous())
        for k in ("old_to_new","space_flags","bare","spaced"):
            self.register_buffer(k,s[k].long().contiguous())
        self.register_buffer("signs",s["compiler.root_sign_masks"].float().contiguous())
        self.register_buffer("lex_out",self.lex[3:].to(precision).contiguous())
        self.register_buffer("rope_cos",(torch.arange(max_context).float()[:,None]*10000.**(-torch.arange(0,self.hd,2).float()/self.hd)[None,:]).cos()[None,None,:,:])
        self.register_buffer("rope_sin",(torch.arange(max_context).float()[:,None]*10000.**(-torch.arange(0,self.hd,2).float()/self.hd)[None,:]).sin()[None,None,:,:])
        for k,v in {"down":"root_conditioner.down.weight","up":"root_conditioner.up.weight","rc":"rc.linear.weight","rb":"rc.linear.bias","mc":"mc.linear.weight","mb":"mc.linear.bias","sw":"space_head.weight","sb":"space_head.bias","tailq":"tail_q.weight","tailw":"tail_w.weight"}.items():
            self.register_buffer(k,s["decoder."+v].to(precision).contiguous())
        self.root_slots=LocalSlots(s,"decoder.root.",precision,False)
        self.morph_slots=LocalSlots(s,"decoder.morph.",precision,True)
        c=self.old_to_new
        singleton=self.lex[c]+(((self.space_flags.float()-.5)*(self.spaced[c]>=0)).unsqueeze(-1))*self.space
        self.register_buffer("singleton_table",rms(singleton,self.rn).contiguous())
    @torch.jit.export
    def cache(self,capacity:int)->Tuple[Tensor,Tensor]:
        if capacity<=0 or capacity>self.max_context:raise RuntimeError("Invalid cache capacity")
        shape=[self.layers,1,self.heads,capacity,self.hd]
        k=self.lex_out.new_empty(shape)
        return k,torch.empty_like(k)
    @torch.jit.export
    def singleton(self,ids:Tensor)->Tensor:
        return self.singleton_table[ids].reshape(1,-1,self.d)
    @torch.jit.export
    def compose(self,roots:Tensor,rl:Tensor,morphs:Tensor,ml:Tensor)->Tensor:
        # Padded input rows, root/morph lengths are independent.
        ri=torch.arange(roots.size(1),device=roots.device)
        mi=torch.arange(morphs.size(1),device=morphs.device)
        rc=self.old_to_new[roots]
        rm=ri.unsqueeze(0)<rl.unsqueeze(1)
        mm=mi.unsqueeze(0)<ml.unsqueeze(1)
        r=(self.lex[rc]*self.signs[:roots.size(1)].unsqueeze(0)*rm.unsqueeze(-1)).sum(1)*rl.float().rsqrt().unsqueeze(-1)
        rw=(1.+ri.float()/16.).unsqueeze(0)*rl.float().rsqrt().unsqueeze(1)
        sc=((self.space_flags[roots].float()-.5)*(self.spaced[rc]>=0)*rw*rm).sum(1)
        r=rms(r+sc.unsqueeze(-1)*self.space,self.rn)
        mw=(1.+mi.float()/16.).unsqueeze(0)*ml.clamp_min(1).float().rsqrt().unsqueeze(1)
        m=(self.morph[morphs]*mw.unsqueeze(-1)*mm.unsqueeze(-1)).sum(1)
        out=torch.where((ml>0).unsqueeze(-1),rms(r+m,self.on),r)
        return out.unsqueeze(0)
    def forward(self,x:Tensor,k:Tensor,v:Tensor,pos:int)->Tensor:
        n=x.size(1)
        if pos<0 or pos+n>k.size(3) or (pos>0 and n!=1):raise RuntimeError("Cache bounds")
        cos=self.rope_cos[:,:,pos:pos+n]
        sin=self.rope_sin[:,:,pos:pos+n]
        for i,block in enumerate(self.blocks):
            x=block(x,cos,sin,k[i],v[i],pos)
        return rms(x,self.bn)
    @torch.jit.export
    def first_logits(self,h:Tensor)->Tensor:
        return F.linear(h.reshape(1,-1).to(self.lex_out.dtype),self.lex_out)
    def pick(self,z:Tensor,temp:float,topk:int)->Tensor:
        if temp<=0.:return z.argmax(-1)
        k=min(topk,z.size(-1))
        vals,ids=z.float().topk(k,-1)
        return ids.gather(-1,torch.multinomial((vals/temp).softmax(-1),1)).squeeze(-1)
    def count(self,z:Tensor)->Tensor:
        zz=z.double();k=zz.size(-1)-2
        scores=torch.cat((zz[:,:k],zz[:,k:k+1]+F.logsigmoid(zz[:,k+1:])),dim=-1)
        return scores.argmax(-1)
    @torch.jit.export
    def predict(self,h:Tensor,temp:float,topk:int)->Tuple[Tensor,Tensor]:
        h=h.reshape(1,-1)
        root=self.pick(self.first_logits(h),temp,topk)+3
        flag=(F.linear(h.to(self.sw.dtype),self.sw,self.sb).squeeze(-1)>0)&(self.spaced[root]>=0)
        first=torch.where(flag,self.spaced[root],self.bare[root])
        emb=self.lex[root]
        e=emb*torch.rsqrt(emb.square().mean(-1,keepdim=True)+1e-6)
        q=h+F.linear(F.silu(F.linear(e.to(self.down.dtype),self.down)),self.up)
        nr=self.count(F.linear(q.to(self.rc.dtype),self.rc,self.rb))+1
        nm=self.count(F.linear(q.to(self.mc.dtype),self.mc,self.mb))
        counts=torch.cat((nr,nm)).cpu()
        a=int(counts[0].item());b=int(counts[1].item())
        if a<1 or b<0 or a+b>64:raise RuntimeError("Slot limit")
        r=first
        if a>1:
            tail=self.root_slots(q,a)
            # RMSNorm operates on BF16 input in training and returns BF16.
            z=rms(tail.float(),self.dn,0.0078125 if tail.dtype==torch.bfloat16 else 1.1920928955078125e-7).to(tail.dtype)
            zs=F.linear(F.linear(z.to(self.tailq.dtype),self.tailq),self.tailw)
            r=torch.cat((r,self.bare[self.pick(zs,temp,topk)+3]))
        m=r.new_empty((0,))
        if b>0:m=self.pick(self.morph_slots(q,b),temp,topk)
        return r,m
