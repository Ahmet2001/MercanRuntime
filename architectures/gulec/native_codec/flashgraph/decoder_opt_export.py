"""Exact-weight experimental batch=1 inference-only decoder optimizations."""
import sys
from typing import Tuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from model import rms

class Faster(nn.Module):
    def __init__(self,old,delta,rp,rl,mp,ml):
        super().__init__()
        self.ref=old
        self.register_buffer("delta",delta)
        self.register_buffer("rp",rp);self.register_buffer("rl",rl)
        self.register_buffer("mp",mp);self.register_buffer("ml",ml)
    @torch.jit.export
    def cache(self,c:int)->Tuple[Tensor,Tensor]:
        return self.ref.cache(c)
    @torch.jit.export
    def singleton(self,ids:Tensor)->Tensor:
        return self.ref.singleton(ids)
    @torch.jit.export
    def compose(self,r:Tensor,rl:Tensor,m:Tensor,ml:Tensor)->Tensor:
        return self.ref.compose(r,rl,m,ml)
    def forward(self,x:Tensor,k:Tensor,v:Tensor,pos:int)->Tensor:
        return self.ref(x,k,v,pos)
    def pick(self,z:Tensor,temp:float,topk:int)->Tensor:
        if temp<=0.:return z.argmax(-1)
        k=min(topk,z.size(-1))
        vals,ids=z.float().topk(k,-1)
        return ids.gather(-1,torch.multinomial((vals/temp).softmax(-1),1)).squeeze(-1)
    def count(self,z:Tensor)->Tensor:
        zz=z.double();k=zz.size(-1)-2
        return torch.cat((zz[:,:k],zz[:,k:k+1]+F.logsigmoid(zz[:,k+1:])),dim=-1).argmax(-1)
    def root_local(self,q:Tensor,a:int)->Tensor:
        z=F.linear(q.to(self.ref.root_slots.c.dtype).expand(a-1,-1),self.ref.root_slots.c,self.ref.root_slots.cb)+self.rp[a,:a-1]+self.rl[a,:a-1]
        return F.linear(F.silu(z),self.ref.root_slots.o,self.ref.root_slots.ob)
    def morph_local(self,q:Tensor,b:int)->Tensor:
        if b==1:return self.ref.morph_slots(q,b)
        z=F.linear(q.to(self.ref.morph_slots.c.dtype).expand(b,-1),self.ref.morph_slots.c,self.ref.morph_slots.cb)+self.mp[b,:b]+self.ml[b,:b]
        return F.linear(F.silu(z),self.ref.morph_slots.o,self.ref.morph_slots.ob)
    def run(self,h:Tensor,temp:float,topk:int,slots:bool,table:bool)->Tuple[Tensor,Tensor]:
        h=h.reshape(1,-1)
        root=self.pick(F.linear(h.to(self.ref.lex_out.dtype),self.ref.lex_out),temp,topk)+3
        flag=(F.linear(h.to(self.ref.sw.dtype),self.ref.sw,self.ref.sb).squeeze(-1)>0)&(self.ref.spaced[root]>=0)
        first=torch.where(flag,self.ref.spaced[root],self.ref.bare[root])
        if table:
            q=h+self.delta[root]
        else:
            emb=self.ref.lex[root];e=emb*torch.rsqrt(emb.square().mean(-1,keepdim=True)+1e-6)
            q=h+F.linear(F.silu(F.linear(e.to(self.ref.down.dtype),self.ref.down)),self.ref.up)
        nr=self.count(F.linear(q.to(self.ref.rc.dtype),self.ref.rc,self.ref.rb))+1
        nm=self.count(F.linear(q.to(self.ref.mc.dtype),self.ref.mc,self.ref.mb))
        # One D2H synchronization suffices for the common singleton path.
        header=torch.cat((first,nr,nm)).cpu()
        a=int(header[1].item());b=int(header[2].item())
        if a<1 or b<0 or a+b>64:raise RuntimeError("Slot limit")
        if a==1 and b==0:return header[:1],header[:0]
        tail_ids=first.new_empty((0,));m=first.new_empty((0,))
        if a>1:
            tail=self.root_local(q,a) if slots else self.ref.root_slots(q,a)
            z=rms(tail.float(),self.ref.dn,0.0078125 if tail.dtype==torch.bfloat16 else 1.1920928955078125e-7).to(tail.dtype)
            zs=F.linear(F.linear(z.to(self.ref.tailq.dtype),self.ref.tailq),self.ref.tailw)
            tail_ids=self.ref.bare[self.pick(zs,temp,topk)+3]
        if b>0:m=self.pick(self.morph_local(q,b) if slots else self.ref.morph_slots(q,b),temp,topk)
        rest=torch.cat((tail_ids,m)).cpu()
        return torch.cat((header[:1],rest[:a-1])),rest[a-1:]
    @torch.jit.export
    def predict_sync(self,h:Tensor,temp:float,topk:int)->Tuple[Tensor,Tensor]:
        return self.run(h,temp,topk,False,False)
    @torch.jit.export
    def predict_slots(self,h:Tensor,temp:float,topk:int)->Tuple[Tensor,Tensor]:
        return self.run(h,temp,topk,True,False)
    @torch.jit.export
    def predict_table(self,h:Tensor,temp:float,topk:int)->Tuple[Tensor,Tensor]:
        return self.run(h,temp,topk,True,True)

def project_slots(slot,max_n,start):
    # Compute positional terms separately, with the exact reference tensor shape
    # for each slot count. Do not combine their BF16 additions.
    width=slot.p.size(0)
    pp=torch.zeros((max_n+1,max_n,width),device=slot.p.device,dtype=slot.p.dtype)
    ll=torch.zeros_like(pp)
    for n in range(max(1,start+1),max_n+1):
        if slot.is_morph and n==1:continue
        pos=torch.arange(start,n,device=slot.p.device)
        length=torch.full_like(pos,n)
        pp[n,:n-start]=F.linear(slot.features(pos),slot.p)
        ll[n,:n-start]=F.linear(slot.features(length),slot.l)
    return pp.cpu(),ll.cpu()

def main():
    torch.set_num_threads(1)
    torch._C._set_graph_executor_optimize(False)
    old=torch.jit.load(sys.argv[1],map_location="cuda").eval()
    with torch.inference_mode():
        max_r=int(old.rc.size(0)-1);max_m=int(old.mc.size(0)-2)
        assert max_r>=1 and max_m>=1
        print("SLOT_LIMITS",max_r,max_m,"lex_rows",old.lex.size(0),flush=True)
        rp,rl=project_slots(old.root_slots,max_r,1)
        mp,ml=project_slots(old.morph_slots,max_m,0)
        # The output of the root conditioner depends ONLY on the lexical root.
        # Compute each row at reference shape 1 x d, not a different GEMM shape.
        delta=torch.empty((old.lex.size(0),old.lex.size(1)),dtype=old.up.dtype,device="cuda")
        for i in range(old.lex.size(0)):
            emb=old.lex[i:i+1]
            e=emb*torch.rsqrt(emb.square().mean(-1,keepdim=True)+1e-6)
            delta[i:i+1]=F.linear(F.silu(F.linear(e.to(old.down.dtype),old.down)),old.up)
        torch.cuda.synchronize()
        print("TABLE_BYTES",delta.numel()*delta.element_size(), "slot_bytes",sum(t.numel()*t.element_size() for t in [rp,rl,mp,ml]),flush=True)
        # Strong numerical probe for the precomputed conditioner: direct gather
        # from the exact reference shape on the export GPU.
        for i in [0,1,2,100,old.lex.size(0)//2,old.lex.size(0)-1]:
            emb=old.lex[i:i+1];e=emb*torch.rsqrt(emb.square().mean(-1,keepdim=True)+1e-6)
            assert torch.equal(delta[i:i+1], F.linear(F.silu(F.linear(e.to(old.down.dtype),old.down)),old.up))
        delta=delta.cpu();old=old.cpu()
        m=torch.jit.script(Faster(old,delta,rp,rl,mp,ml).eval())
        m.save(sys.argv[2])
        print("FAST_EXPORT_DONE",sys.argv[2],flush=True)
if __name__=="__main__":main()
