// Gulec root-conditioned vMTP decoder for the pretokenized FP32 Mercan profile.
// Preserves the main branch's signed CST, causal RoPE/KV and local prediction
// factorization. No Torch, CUDA, JVM, dynamic plugins or model-executable code.
#include "mercan.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#elif defined(GULEC_VMTP_CBLAS)
#include <cblas.h>
#endif

namespace {
constexpr size_t D=896,L=28,H=14,HD=64,FF=3456,LEX=32000,MORPH=337;
constexpr float EPS=std::numeric_limits<float>::epsilon();
constexpr size_t MAXCTX=4096,SLOTS=64;
using F=std::vector<float>;
thread_local std::string err;
void require(bool b,const char *m){if(!b)throw std::runtime_error(m);}
struct Mapping {
    const unsigned char *p=nullptr; size_t n=0;
    explicit Mapping(const char *path){
        require(path&&*path,"missing model path");
        uint32_t endian=1;
        require(*reinterpret_cast<unsigned char*>(&endian)==1&&sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"little endian IEEE FP32 required");
#if defined(_WIN32)
        const int count=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,nullptr,0);
        require(count>0,"invalid UTF-8 model path");
        std::wstring wide(size_t(count),L'\0');
        require(MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,path,-1,wide.data(),count)==count,"model path conversion failed");
        HANDLE file=CreateFileW(wide.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        if(file==INVALID_HANDLE_VALUE)throw std::runtime_error("cannot open model (Win32 "+std::to_string(GetLastError())+")");
        LARGE_INTEGER size{};
        if(GetFileType(file)!=FILE_TYPE_DISK||!GetFileSizeEx(file,&size)||size.QuadPart<=0||
           uint64_t(size.QuadPart)>uint64_t(4)*1024*1024*1024||
           uint64_t(size.QuadPart)>std::numeric_limits<size_t>::max()){
            CloseHandle(file);throw std::runtime_error("invalid model file size");
        }
        n=size_t(size.QuadPart);
        HANDLE mapping=CreateFileMappingW(file,nullptr,PAGE_READONLY,0,0,nullptr);
        const DWORD map_error=mapping?0:GetLastError();CloseHandle(file);
        if(!mapping)throw std::runtime_error("CreateFileMappingW failed (Win32 "+std::to_string(map_error)+")");
        void* view=MapViewOfFile(mapping,FILE_MAP_READ,0,0,0);
        const DWORD view_error=view?0:GetLastError();CloseHandle(mapping);
        if(!view)throw std::runtime_error("MapViewOfFile failed (Win32 "+std::to_string(view_error)+")");
        p=static_cast<const unsigned char*>(view);
#else
        int fd=open(path,O_RDONLY);require(fd>=0,"cannot open model");
        struct stat s{};
        if(fstat(fd,&s)||!S_ISREG(s.st_mode)||s.st_size<=0||uint64_t(s.st_size)>uint64_t(4)*1024*1024*1024){close(fd);throw std::runtime_error("invalid model file size");}
        n=size_t(s.st_size);
        auto a=mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        require(a!=MAP_FAILED,"mmap failed");p=static_cast<const unsigned char*>(a);
#endif
    }
    Mapping(const Mapping&)=delete; Mapping& operator=(const Mapping&)=delete;
    ~Mapping(){
#if defined(_WIN32)
        if(p)UnmapViewOfFile(p);
#else
        if(p)munmap(const_cast<unsigned char*>(p),n);
#endif
    }
};
struct Reader {
    const Mapping&m;size_t pos=0;
    const unsigned char *take(size_t n){require(pos<=m.n&&n<=m.n-pos,"truncated GGUF");auto p=m.p+pos;pos+=n;return p;}
    template<class T>T get(){T t;std::memcpy(&t,take(sizeof(T)),sizeof(T));return t;}
    std::string str(){auto n=get<uint64_t>();require(n<=8u*1024*1024,"oversized GGUF string");auto p=take(size_t(n));return std::string(reinterpret_cast<const char*>(p),size_t(n));}
};
struct Tensor {
    std::vector<size_t> shape;
    size_t n=0,off=0; uint32_t type=0;
    const unsigned char* data=nullptr;
    const float* f()const{require(type==0,"expected FP32");return reinterpret_cast<const float*>(data);}
    const int32_t* i()const{require(type==26,"expected I32");return reinterpret_cast<const int32_t*>(data);}
};
struct Container {
    Mapping map;
    std::map<std::string,Tensor> tensors;
    std::map<std::string,std::string> strings;
    std::map<std::string,uint64_t> ints;
    explicit Container(const char *path):map(path){
        Reader r{map};require(!std::memcmp(r.take(4),"GGUF",4),"bad GGUF magic");
        require(r.get<uint32_t>()==3,"expected GGUF v3");
        auto nt=r.get<uint64_t>(), nm=r.get<uint64_t>();
        require(nt>0&&nt<=4096&&nm>0&&nm<=128,"unsupported GGUF header size");
        std::map<std::string,bool> seen;
        for(uint64_t j=0;j<nm;++j){
            auto k=r.str();require(seen.emplace(k,true).second,"duplicate GGUF metadata");
            auto ty=r.get<uint32_t>();
            if(ty==8)strings.emplace(k,r.str());
            else if(ty==4)ints.emplace(k,r.get<uint32_t>());
            else if(ty==10)ints.emplace(k,r.get<uint64_t>());
            else if(ty==9){require(r.get<uint32_t>()==0,"unsupported metadata array");auto n=r.get<uint64_t>();require(n<=8u*1024*1024,"oversized metadata array");r.take(size_t(n));}
            else throw std::runtime_error("unsupported metadata type for vMTP FP32 profile");
        }
        require(strings["mercan.format"]=="mercan"&&ints["mercan.format_version"]==1&&ints["mercan.runtime_abi"]==1,"unsupported Mercan ABI");
        require(strings["general.architecture"]=="gulec-vmtp"&&strings["mercan.model_family"]=="gulec-vmtp","not Gulec vMTP");
        require(strings["gulec-vmtp.profile"]=="experimental.cpu.pretokenized.fp32.v1","unsupported vMTP profile");
        require(strings["mercan.tokenizer.type"]=="gulec_mixed_root_control_v4"&&strings["mercan.tokenizer.surface_vocab_sha256"]=="72412d981dac65a29d1767bc98821fc2bcffc2de53c534e7c719598515bfb600"&&strings["mercan.tokenizer.morph_contract_sha256"]=="46a3d84314a0db66c37b848ea3318f63b7608b31e51b681e9da58726b26cd2a1","unsupported tokenizer identity");
        require(ints["general.alignment"]==32&&ints["gulec-vmtp.embedding_length"]==D&&ints["gulec-vmtp.block_count"]==L&&ints["gulec-vmtp.attention.head_count"]==H&&ints["gulec-vmtp.feed_forward_length"]==FF&&ints["gulec-vmtp.context_length"]==MAXCTX&&ints["gulec-vmtp.lexical_vocab"]==LEX&&ints["gulec-vmtp.morph_vocab"]==MORPH,"unsupported model geometry");
        for(uint64_t j=0;j<nt;++j){
            auto k=r.str();auto nd=r.get<uint32_t>();require(nd>=1&&nd<=4,"bad tensor dimensions");
            Tensor t;t.n=1;
            for(uint32_t i=0;i<nd;++i){auto d=r.get<uint64_t>();require(d>0&&d<=map.n/4&&t.n<=map.n/4/d,"tensor size overflow");t.n*=size_t(d);t.shape.push_back(size_t(d));}
            std::reverse(t.shape.begin(),t.shape.end());t.type=r.get<uint32_t>();require(t.type==0||t.type==26,"vMTP expects FP32/I32 tensors");
            auto off=r.get<uint64_t>();require(off<=map.n&&off%32==0,"bad tensor offset");t.off=size_t(off);
            require(tensors.emplace(k,std::move(t)).second,"duplicate tensor");
        }
        require(r.pos<=std::numeric_limits<size_t>::max()-31,"alignment overflow");
        size_t start=(r.pos+31)&~size_t(31),end=0;
        require(start<=map.n,"truncated tensor data");
        std::vector<Tensor*> ordered;
        for(auto &x:tensors)ordered.push_back(&x.second);
        std::sort(ordered.begin(),ordered.end(),[](auto a,auto b){return a->off<b->off;});
        for(auto t:ordered){
            require(t->off>=end&&t->off<=map.n-start&&t->n<=(map.n-start-t->off)/4,"overlapping/truncated tensor");
            t->data=map.p+start+t->off;end=t->off+t->n*4;
        }
        require(end==map.n-start,"unexpected trailing tensor data");
    }
    const Tensor& get(const std::string&n)const{auto i=tensors.find(n);if(i==tensors.end())throw std::runtime_error("missing tensor "+n);return i->second;}
    const float* f(const std::string&n,std::initializer_list<size_t>shape)const{auto&t=get(n);if(t.shape!=std::vector<size_t>(shape))throw std::runtime_error("weight shape mismatch: "+n);return t.f();}
    const int32_t* i(const std::string&n,size_t len)const{auto&t=get(n);if(t.shape!=std::vector<size_t>{len})throw std::runtime_error("index shape mismatch: "+n);return t.i();}
};
struct Matrix{const float*p=nullptr;size_t rows=0,cols=0;};
Matrix mat(const Container& c,const std::string& n,size_t rows=0,size_t cols=0){
    auto&t=c.get(n);if(t.shape.size()!=2||(rows&&t.shape[0]!=rows)||(cols&&t.shape[1]!=cols))throw std::runtime_error("matrix shape mismatch: "+n);
    return {t.f(),t.shape[0],t.shape[1]};
}
const float* bias(const Container&c,const std::string&n,size_t rows){return c.f(n,{rows});}
float dot(const float*a,const float*b,size_t n){
#if defined(__APPLE__)
    float out=0;vDSP_dotpr(a,1,b,1,&out,n);return out;
#else
    float s0=0,s1=0,s2=0,s3=0;size_t k=0;
    for(;k<n-n%4;k+=4){s0+=a[k]*b[k];s1+=a[k+1]*b[k+1];s2+=a[k+2]*b[k+2];s3+=a[k+3]*b[k+3];}
    float s=(s0+s1)+(s2+s3);for(;k<n;++k)s+=a[k]*b[k];return s;
#endif
}
F linear(const F& x,const Matrix&w,const float*b=nullptr){
    require(x.size()==w.cols,"linear input shape");F y(w.rows);
#if defined(__APPLE__) || defined(GULEC_VMTP_CBLAS)
    cblas_sgemv(CblasRowMajor,CblasNoTrans,int(w.rows),int(w.cols),1.f,w.p,int(w.cols),x.data(),1,0.f,y.data(),1);
#else
    for(size_t j=0;j<w.rows;++j)y[j]=dot(x.data(),w.p+j*w.cols,w.cols);
#endif
    if(b){for(size_t j=0;j<w.rows;++j)y[j]+=b[j];}
    return y;
}
F rms(const F&x,const float*w,float eps=EPS){
    F y(x.size());float scale=1.f/std::sqrt(dot(x.data(),x.data(),x.size())/float(x.size())+eps);
    for(size_t j=0;j<x.size();++j)y[j]=x[j]*scale*(w?w[j]:1.f);
    return y;
}
void add(F&x,const F&y){require(x.size()==y.size(),"residual shape");for(size_t j=0;j<x.size();++j)x[j]+=y[j];}
float silu(float v){return v/(1.f+std::exp(-v));}
float gelu(float v){return .5f*v*(1.f+std::erf(v*0.7071067811865475f));}
F feature(size_t n){
    F f(32);for(size_t j=0;j<16;++j){float a=float(n)*std::exp(-std::log(10000.f)*float(2*j)/32.f);f[j]=std::sin(a);f[j+16]=std::cos(a);}return f;
}
struct Slot {
    Matrix c,p,l,o;const float*cb=nullptr,*ob=nullptr;
    F fast;
    bool morph=false;size_t limit=0;
    std::vector<F> pos_terms,len_terms;
    Slot(const Container& a,const std::string& key,bool m,size_t max):morph(m),limit(max){
        c=mat(a,key+"c.weight",0,D);require(c.rows<=D,"slot width");
        p=mat(a,key+"p.weight",c.rows,32);l=mat(a,key+"l.weight",c.rows,32);o=mat(a,key+"out.weight",0,c.rows);
        cb=bias(a,key+"c.bias",c.rows);ob=bias(a,key+"out.bias",o.rows);
        require(limit<=SLOTS,"unsupported slot count");
        if(morph){auto b=bias(a,key+"fast_bias",c.rows);fast.resize(c.rows);for(size_t i=0;i<c.rows;++i)fast[i]=cb[i]+b[i];}
        // Main's slot projection optimization, with separate addition order.
        for(size_t i=0;i<=limit;++i){pos_terms.push_back(linear(feature(i),p));len_terms.push_back(linear(feature(i),l));}
    }
    F common(const F&q,size_t count)const{return linear(q,c,morph&&count==1?fast.data():cb);}
    F at(const F&common,size_t pos,size_t count)const{
        require(count<=limit&&pos<count,"local slot bounds");F z=common;
        if(!(morph&&count==1)){add(z,pos_terms[pos]);add(z,len_terms[count]);}
        for(auto&v:z)v=silu(v);
        return linear(z,o,ob);
    }
};
struct Layer {
    const float *n1,*n2,*b1,*b2;
    Matrix qkv,o,f1,f2;
    Layer(const Container&c,size_t i){
        auto p="backbone.blocks."+std::to_string(i)+".";
        n1=c.f(p+"n1.weight",{D});n2=c.f(p+"n2.weight",{D});
        qkv=mat(c,p+"qkv.weight",3*D,D);o=mat(c,p+"o.weight",D,D);
        f1=mat(c,p+"ff.0.weight",FF,D);f2=mat(c,p+"ff.2.weight",D,FF);
        b1=bias(c,p+"ff.0.bias",FF);b2=bias(c,p+"ff.2.bias",D);
    }
};
struct Model {
    Container c;size_t compact;
    Matrix lex,morph,down,up,rc,mc,sw,tailq,tailw;
    const float *space,*rn,*on,*bn,*dn,*rb,*mb,*sb;
    const int32_t *signs;
    const int32_t *map,*flags,*bare,*spaced;
    std::vector<Layer> layers;
    std::unique_ptr<Slot> root_slots,morph_slots;
    explicit Model(const char*path):c(path){
        lex=mat(c,"compiler.lexical.weight",0,D);compact=lex.rows;require(compact>3&&compact<=LEX,"compact lexical size");
        morph=mat(c,"compiler.S.emb.weight",MORPH,D);
        space=c.f("compiler.space_embedding",{D});rn=c.f("compiler.C.norm.weight",{D});
        on=c.f("compiler.T.norm.weight",{D});bn=c.f("backbone.norm.weight",{D});dn=c.f("decoder.norm.weight",{D});
        {auto &t=c.get("compiler.root_sign_masks");require(t.shape==std::vector<size_t>{512,D},"sign mask shape");signs=t.i();}
        for(size_t i=0;i<512*D;++i)require(signs[i]==1||signs[i]==-1,"invalid sign mask");
        map=c.i("old_to_new",LEX);flags=c.i("space_flags",LEX);bare=c.i("bare",compact);spaced=c.i("spaced",compact);
        for(size_t i=0;i<LEX;++i)require(map[i]>=0&&size_t(map[i])<compact&&(flags[i]==0||flags[i]==1),"invalid lexical mapping");
        for(size_t i=0;i<compact;++i){require(bare[i]>=-1&&bare[i]<int(LEX)&&spaced[i]>=-1&&spaced[i]<int(LEX),"invalid inverse mapping");if(i>=3)require(bare[i]>=3||spaced[i]>=3,"missing lexical mapping");}
        down=mat(c,"decoder.root_conditioner.down.weight",128,D);up=mat(c,"decoder.root_conditioner.up.weight",D,128);
        rc=mat(c,"decoder.rc.linear.weight",0,D);mc=mat(c,"decoder.mc.linear.weight",0,D);
        require(rc.rows>=3&&rc.rows<=65&&mc.rows>=3&&mc.rows<=66,"count head bounds");
        rb=bias(c,"decoder.rc.linear.bias",rc.rows);mb=bias(c,"decoder.mc.linear.bias",mc.rows);
        sw=mat(c,"decoder.space_head.weight",1,D);sb=bias(c,"decoder.space_head.bias",1);
        tailq=mat(c,"decoder.tail_q.weight",0,D);tailw=mat(c,"decoder.tail_w.weight",compact-3,tailq.rows);
        root_slots=std::make_unique<Slot>(c,"decoder.root.",false,rc.rows-1);
        morph_slots=std::make_unique<Slot>(c,"decoder.morph.",true,mc.rows-2);
        require(root_slots->o.rows==D&&morph_slots->o.rows==MORPH,"local head output geometry");
        for(size_t i=0;i<L;++i)layers.emplace_back(c,i);
    }
    void check(const mercan_gulec_vmtp_unit&u)const{
        require(u.root_count>0&&u.root_count<=SLOTS&&u.morph_count<=SLOTS-u.root_count,"unit slot bounds");
        for(size_t i=0;i<u.root_count;++i)require(u.roots[i]>=0&&u.roots[i]<int(LEX),"invalid root ID");
        for(size_t i=0;i<u.morph_count;++i)require(u.morphs[i]>=0&&u.morphs[i]<int(MORPH),"invalid morph ID");
    }
    F compose(const mercan_gulec_vmtp_unit&u)const{
        check(u);F r(D,0.f);
        float inv=1.f/std::sqrt(float(u.root_count)),sc=0;
        if(u.root_count==1){
            auto id=u.roots[0];auto k=map[id];auto p=lex.p+size_t(k)*D;
            float s=(float(flags[id])-.5f)*float(spaced[k]>=0);
            for(size_t j=0;j<D;++j)r[j]=p[j]+s*space[j];
        }else{
            for(size_t i=0;i<u.root_count;++i){
                int id=u.roots[i],k=map[id];auto p=lex.p+size_t(k)*D;auto sg=signs+i*D;
                for(size_t j=0;j<D;++j)r[j]+=p[j]*sg[j];
                sc+=(float(flags[id])-.5f)*float(spaced[k]>=0)*(1.f+float(i)/16.f)*inv;
            }
            for(size_t j=0;j<D;++j)r[j]=r[j]*inv+sc*space[j];
        }
        r=rms(r,rn);
        if(u.morph_count){F m(D,0.f);float s=1.f/std::sqrt(float(u.morph_count));
            for(size_t i=0;i<u.morph_count;++i){auto p=morph.p+size_t(u.morphs[i])*D;float w=(1.f+float(i)/16.f)*s;for(size_t j=0;j<D;++j)m[j]+=p[j]*w;}
            add(r,m);r=rms(r,on);
        }
        return r;
    }
};
struct Context {
    std::shared_ptr<const Model> m;
    size_t capacity,pos=0;
    F keys,values,cosines,sines,hidden;
    std::mt19937_64 rng;
    Context(std::shared_ptr<const Model> a,size_t n,uint64_t seed):m(std::move(a)),capacity(n),rng(seed){
        require(n>0&&n<=MAXCTX,"invalid context size");
        keys.resize(L*n*D);values.resize(L*n*D);cosines.resize(n*HD/2);sines.resize(n*HD/2);
        for(size_t i=0;i<n;++i)for(size_t j=0;j<HD/2;++j){float v=float(i)*std::pow(10000.f,-float(2*j)/float(HD));cosines[i*HD/2+j]=std::cos(v);sines[i*HD/2+j]=std::sin(v);}
    }
    void rope(float*x)const{
        for(size_t j=0;j<HD/2;++j){float a=x[j],b=x[j+HD/2],c=cosines[pos*HD/2+j],s=sines[pos*HD/2+j];x[j]=a*c-b*s;x[j+HD/2]=b*c+a*s;}
    }
    F attention(F& qkv,size_t layer){
        for(size_t h=0;h<H;++h){rope(qkv.data()+h*HD);rope(qkv.data()+D+h*HD);}
        auto k=keys.data()+layer*capacity*D;auto v=values.data()+layer*capacity*D;
        std::copy_n(qkv.data()+D,D,k+pos*D);std::copy_n(qkv.data()+2*D,D,v+pos*D);
        F a(D,0.f),scores(pos+1);
        for(size_t h=0;h<H;++h){auto q=qkv.data()+h*HD;
            float mx=-std::numeric_limits<float>::infinity();
            for(size_t i=0;i<=pos;++i){scores[i]=dot(q,k+i*D+h*HD,HD)/8.f;mx=std::max(mx,scores[i]);}
            float den=0;for(float&s:scores){s=std::exp(s-mx);den+=s;}
            for(size_t i=0;i<=pos;++i){float p=scores[i]/den;auto vv=v+i*D+h*HD;for(size_t j=0;j<HD;++j)a[h*HD+j]+=p*vv[j];}
        }return a;
    }
    void decode(const mercan_gulec_vmtp_unit&u){
        require(pos<capacity,"context full");F x=m->compose(u);
        for(size_t i=0;i<L;++i){auto&b=m->layers[i];auto qkv=linear(rms(x,b.n1),b.qkv);add(x,linear(attention(qkv,i),b.o));auto f=linear(rms(x,b.n2),b.f1,b.b1);for(auto&z:f)z=gelu(z);add(x,linear(f,b.f2,b.b2));}
        auto h=rms(x,m->bn);for(float v:h)require(std::isfinite(v),"nonfinite hidden state");
        hidden=std::move(h);++pos;
    }
    size_t pick(const F&z,float temp,uint32_t top){
        require(!z.empty(),"empty logits");
        for(float v:z)require(std::isfinite(v),"nonfinite logits");
        if(temp==0.f)return size_t(std::max_element(z.begin(),z.end())-z.begin());
        size_t k=std::min<size_t>(top,z.size());std::vector<size_t> ids(z.size());std::iota(ids.begin(),ids.end(),0);
        std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),[&](auto a,auto b){return z[a]!=z[b]?z[a]>z[b]:a<b;});
        std::vector<double>w(k);for(size_t i=0;i<k;++i)w[i]=std::exp((double(z[ids[i]])-z[ids[0]])/temp);
        return ids[std::discrete_distribution<size_t>(w.begin(),w.end())(rng)];
    }
    static size_t count(const F&z){
        size_t k=z.size()-2;double v=z[k+1],logsig=-std::max(0.,-v)-std::log1p(std::exp(-std::abs(v)));
        double best=double(z[k])+logsig;size_t idx=k;
        for(size_t i=0;i<k;++i)if(double(z[i])>=best){if(double(z[i])>best||i<idx){best=z[i];idx=i;}}
        return idx;
    }
    mercan_gulec_vmtp_unit predict(float temp,uint32_t top){
        require(pos>0&&hidden.size()==D,"decode a unit before prediction");
        require(std::isfinite(temp)&&temp>=0.f&&top>0,"invalid sampling parameters");
        Matrix tied{m->lex.p+3*D,m->compact-3,D};size_t root=pick(linear(hidden,tied),temp,top)+3;
        bool sp=linear(hidden,m->sw,m->sb)[0]>0.f&&m->spaced[root]>=0;
        int first=sp?m->spaced[root]:m->bare[root];require(first>=0&&first<int(LEX),"invalid first-root mapping");
        F e(m->lex.p+root*D,m->lex.p+(root+1)*D);F z=linear(rms(e,nullptr,1e-6f),m->down);
        for(auto&v:z)v=silu(v);
        F q=hidden;add(q,linear(z,m->up));
        size_t a=count(linear(q,m->rc,m->rb))+1,b=count(linear(q,m->mc,m->mb));
        require(a>0&&a+b<=SLOTS,"predicted slot limit");
        mercan_gulec_vmtp_unit out{};out.root_count=uint32_t(a);out.morph_count=uint32_t(b);out.roots[0]=first;
        if(a>1){auto common=m->root_slots->common(q,a);
            for(size_t i=1;i<a;++i){auto r=m->root_slots->at(common,i,a);auto logits=linear(linear(rms(r,m->dn),m->tailq),m->tailw);
                size_t x=pick(logits,temp,top)+3;out.roots[i]=m->bare[x];require(out.roots[i]>=0&&out.roots[i]<int(LEX),"invalid tail root mapping");}
        }
        if(b){auto common=m->morph_slots->common(q,b);for(size_t i=0;i<b;++i)out.morphs[i]=int32_t(pick(m->morph_slots->at(common,i,b),temp,top));}
        m->check(out);return out;
    }
};
template<class T,class Fn>T guarded(T failure,Fn fn){
    err.clear();try{return fn();}catch(const std::exception&e){err=e.what();return failure;}catch(...){err="unknown vMTP error";return failure;}
}
}
struct mercan_gulec_vmtp_model{std::shared_ptr<const Model> impl;};
struct mercan_gulec_vmtp_context{Context impl;mercan_gulec_vmtp_context(std::shared_ptr<const Model>m,size_t n,uint64_t seed):impl(std::move(m),n,seed){}};
extern "C" {
const char* mercan_gulec_vmtp_last_error(){return err.c_str();}
mercan_gulec_vmtp_model* mercan_gulec_vmtp_load(const char*path){return guarded<mercan_gulec_vmtp_model*>(nullptr,[&]{auto p=std::make_unique<mercan_gulec_vmtp_model>();p->impl=std::make_shared<Model>(path);return p.release();});}
void mercan_gulec_vmtp_free(mercan_gulec_vmtp_model*m){delete m;}
mercan_gulec_vmtp_context* mercan_gulec_vmtp_context_create(const mercan_gulec_vmtp_model*m,uint32_t cap,uint64_t seed){return guarded<mercan_gulec_vmtp_context*>(nullptr,[&]{require(m&&m->impl,"missing model");return new mercan_gulec_vmtp_context(m->impl,cap,seed);});}
void mercan_gulec_vmtp_context_free(mercan_gulec_vmtp_context*c){delete c;}
int32_t mercan_gulec_vmtp_reset(mercan_gulec_vmtp_context*c,uint64_t seed){return guarded<int32_t>(-1,[&]{require(c,"missing context");c->impl.pos=0;c->impl.hidden.clear();c->impl.rng.seed(seed);return 0;});}
uint32_t mercan_gulec_vmtp_position(const mercan_gulec_vmtp_context*c){return c?uint32_t(c->impl.pos):0;}
int32_t mercan_gulec_vmtp_decode_unit(mercan_gulec_vmtp_context*c,const mercan_gulec_vmtp_unit*u){return guarded<int32_t>(-1,[&]{require(c&&u,"missing context/unit");c->impl.decode(*u);return 0;});}
int32_t mercan_gulec_vmtp_predict(mercan_gulec_vmtp_context*c,float temp,uint32_t top,mercan_gulec_vmtp_unit*u){return guarded<int32_t>(-1,[&]{require(c&&u,"missing context/output");*u=c->impl.predict(temp,top);return 0;});}
int32_t mercan_gulec_vmtp_hidden(const mercan_gulec_vmtp_context*c,float*out,size_t n){return guarded<int32_t>(-1,[&]{require(c&&out&&n>=D&&c->impl.pos>0,"missing hidden/output");std::copy(c->impl.hidden.begin(),c->impl.hidden.end(),out);return 0;});}
}
