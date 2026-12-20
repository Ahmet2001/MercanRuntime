"""Experimental fixed-capacity, masked, dynamic-position CUDA-graph decode step."""
import sys
from typing import Tuple
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from model import rms

class GraphLayer(nn.Module):
    def __init__(self,old,d,heads,rope):
        super().__init__()
        self.d=int(d);self.heads=int(heads);self.hd=self.d//self.heads;self.rope=rope
        for name in ("n1","n2","qkv","o","f1","b1","f2","b2"):
            self.register_buffer(name,getattr(old,name))
    def forward(self,x:Tensor,cos:Tensor,sin:Tensor,keys:Tensor,values:Tensor,pos:Tensor,cuq:Tensor,cuk:Tensor,used:Tensor)->Tensor:
        z=F.linear(rms(x,self.n1).to(self.qkv.dtype),self.qkv).reshape(1,1,3,self.heads,self.hd).permute(2,0,3,1,4)
        q,k,v=z[0],z[1],z[2]
        if self.rope:
            q1,q2=q.chunk(2,-1);k1,k2=k.chunk(2,-1)
            q=torch.cat((q1*cos-q2*sin,q2*cos+q1*sin),-1).to(q.dtype)
            k=torch.cat((k1*cos-k2*sin,k2*cos+k1*sin),-1).to(k.dtype)
        keys.index_copy_(2,pos,k);values.index_copy_(2,pos,v)
        qq=q.transpose(1,2).reshape(1,self.heads,self.hd)
        kk=keys.transpose(1,2).reshape(keys.size(2),self.heads,self.hd)
        vv=values.transpose(1,2).reshape(values.size(2),self.heads,self.hd)
        aa=torch.ops.aten._flash_attention_forward(qq,kk,vv,cuq,cuk,1,keys.size(2),0.,False,False,seqused_k=used)[0]
        a=aa.reshape(1,1,self.heads,self.hd).transpose(1,2)
        x=x+F.linear(a.transpose(1,2).reshape(1,1,self.d),self.o)
        return x+F.linear(F.gelu(F.linear(rms(x,self.n2).to(self.f1.dtype),self.f1,self.b1)),self.f2,self.b2)

class GraphG(nn.Module):
    def __init__(self,opt):
        super().__init__()
        self.ref=opt
        old=opt.ref
        self.blocks=nn.ModuleList([GraphLayer(b,old.d,old.heads,True) for b in old.blocks.children()])
        self.register_buffer("cuq",torch.tensor([0,1],dtype=torch.int32));self.register_buffer("cuk",torch.tensor([0,512],dtype=torch.int32))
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
    @torch.jit.export
    def predict(self,h:Tensor,temp:float,topk:int)->Tuple[Tensor,Tensor]:
        return self.ref.predict_table(h,temp,topk)
    @torch.jit.export
    def graph_step(self,x:Tensor,k:Tensor,v:Tensor,pos:Tensor)->Tensor:
        cos=self.ref.ref.rope_cos.index_select(2,pos)
        sin=self.ref.ref.rope_sin.index_select(2,pos)
        used=(pos+1).to(torch.int32)
        for i,block in enumerate(self.blocks):
            x=block(x,cos,sin,k[i],v[i],pos,self.cuq,self.cuk,used)
        return rms(x,self.ref.ref.bn)

class GraphT(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.ref=old
        self.blocks=nn.ModuleList([GraphLayer(b,old.d,old.heads,False) for b in old.blocks.children()])
        self.register_buffer("cuq",torch.tensor([0,1],dtype=torch.int32));self.register_buffer("cuk",torch.tensor([0,512],dtype=torch.int32))
    @torch.jit.export
    def cache(self,c:int)->Tuple[Tensor,Tensor]:
        return self.ref.cache(c)
    @torch.jit.export
    def singleton(self,ids:Tensor)->Tensor:
        return self.ref.singleton(ids)
    def forward(self,x:Tensor,k:Tensor,v:Tensor,pos:int)->Tensor:
        return self.ref(x,k,v,pos)
    @torch.jit.export
    def predict(self,h:Tensor,temp:float,topk:int)->Tuple[Tensor,Tensor]:
        return self.ref.predict(h,temp,topk)
    @torch.jit.export
    def graph_step(self,x:Tensor,k:Tensor,v:Tensor,pos:Tensor)->Tensor:
        x=x+self.ref.pos.index_select(0,pos)
        blank=x.new_empty((0,))
        used=(pos+1).to(torch.int32)
        for i,block in enumerate(self.blocks):
            x=block(x,blank,blank,k[i],v[i],pos,self.cuq,self.cuk,used)
        return rms(x,self.ref.bn)

def main():
    torch.set_num_threads(1)
    for name,path,out in [('gulec',sys.argv[1],sys.argv[3]),('transformer',sys.argv[2],sys.argv[4])]:
        ref=torch.jit.load(path,map_location='cpu').eval()
        new=torch.jit.script((GraphG(ref) if name=='gulec' else GraphT(ref)).eval())
        new.save(out)
        print("GRAPH_EXPORTED",name,out,flush=True)
        del new,ref
    try:
        import flash_attn
        print("FLASH_ATTN_AVAILABLE",getattr(flash_attn,"__version__","unknown"),flush=True)
    except Exception as e:print("FLASH_ATTN_UNAVAILABLE",str(e),flush=True)
if __name__=="__main__":main()
