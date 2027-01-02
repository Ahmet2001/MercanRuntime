#include "core/contracts.hpp"
#include <torch/script.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <c10/core/InferenceMode.h>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cerrno>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

using Tensor=at::Tensor;
using IDs=std::vector<int64_t>;
struct Unit { IDs roots,morphs; };
static constexpr int64_t LEX=gulec::V4::lexical_vocab, MORPH=gulec::V4::morph_vocab, START=gulec::V4::start, END=gulec::V4::end;
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static std::string hex(const std::string& s){const char* h="0123456789abcdef";std::string o;for(unsigned char c:s){o+=h[c>>4];o+=h[c&15];}return o;}
static std::string unhex(const std::string& s){require(s.size()%2==0,"invalid hex");std::string o;for(size_t i=0;i<s.size();i+=2){auto d=[](char c)->int{if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("invalid hex");};o+=char(d(s[i])*16+d(s[i+1]));}return o;}
static IDs parse_ids(const std::string& s){std::istringstream is(s);IDs a;int64_t x;while(is>>x)a.push_back(x);require(is.eof(),"bad ids");return a;}
static std::string join(const IDs& ids){std::string s;for(auto x:ids){if(!s.empty())s+=' ';s+=std::to_string(x);}return s;}
static std::vector<Unit> parse(const IDs& a){
    std::vector<Unit> units;
    for(size_t i=0;i<a.size();){
        size_t n=1;
        if(a[i]==gulec::V4::start){
            while(i+n<a.size() && n<gulec::V4::max_frame && a[i+n]!=gulec::V4::end)++n;
            require(i+n<a.size() && n<gulec::V4::max_frame,"unterminated V4 frame");
            ++n;
        }
        auto z=gulec::parse_frame(a.data()+i,n);
        units.push_back({IDs(z.roots.begin(),z.roots.begin()+z.root_count),
                         IDs(z.morphs.begin(),z.morphs.begin()+z.morph_count)});
        i+=n;
    }
    return units;
}
static IDs flatten(const Unit& u){
    require(!u.roots.empty() && u.roots.size()<=gulec::V4::max_slots &&
            u.morphs.size()<=gulec::V4::max_slots-u.roots.size(),"invalid slot count");
    gulec::Unit z;
    z.root_count=u.roots.size(); z.morph_count=u.morphs.size();
    for(size_t i=0;i<z.root_count;++i){
        require(gulec::V4::lexical(u.roots[i]),"invalid root ID");
        z.roots[i]=static_cast<int32_t>(u.roots[i]);
    }
    for(size_t i=0;i<z.morph_count;++i){
        require(gulec::V4::morph(u.morphs[i]),"invalid morph ID");
        z.morphs[i]=static_cast<int32_t>(u.morphs[i]);
    }
    IDs out(gulec::V4::max_frame);
    out.resize(gulec::write_frame(z,out.data(),out.size()));
    return out;
}
#ifdef GULEC_INPROCESS_CODEC
#include "native_codec/native_codec.hpp"
#else
class Codec {
    int fd=-1;std::string pending;
public:
    explicit Codec(const std::string& path){
        fd=socket(AF_UNIX,SOCK_STREAM,0);require(fd>=0,"socket");
        sockaddr_un addr{};addr.sun_family=AF_UNIX;require(path.size()<sizeof(addr.sun_path),"socket path too long");
        std::copy(path.begin(),path.end(),addr.sun_path);
        if(connect(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))<0){close(fd);fd=-1;throw std::runtime_error("codec connection failed");}
        timeval tv{120,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&tv,sizeof tv);setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&tv,sizeof tv);
    }
    ~Codec(){if(fd>=0)close(fd);}
    std::string request(std::string line){
        line+='\n';size_t off=0;
        while(off<line.size()){auto x=send(fd,line.data()+off,line.size()-off,MSG_NOSIGNAL);if(x<0&&errno==EINTR)continue;require(x>0,"codec send failed");off+=size_t(x);}
        while(true){auto i=pending.find('\n');if(i!=std::string::npos){auto r=pending.substr(0,i);pending.erase(0,i+1);if(r.rfind("ERR ",0)==0)throw std::runtime_error(r);return r;}
            char b[4096];auto n=recv(fd,b,sizeof b,0);if(n<0&&errno==EINTR)continue;require(n>0,"codec disconnected");pending.append(b,size_t(n));require(pending.size()<32*1024*1024,"codec response too long");}
    }
    IDs encode(const std::string& s){auto a=request("ENC "+hex(s));require(a.rfind("OK ",0)==0,"encode failed");return parse_ids(a.substr(3));}
    std::pair<bool,std::string> decode(const IDs& a){auto q=request("DEC "+join(a));if(q=="INVALID")return {false,{}};require(q.rfind("OK ",0)==0,"decode failed");return {true,unhex(q.substr(3))};}
    int64_t count_bpe(const std::string& s){auto a=request("COUNT "+hex(s));require(a.rfind("OK ",0)==0,"count failed");return std::stoll(a.substr(3));}
};
#endif
static IDs cpu_ids(Tensor t){t=t.to(at::kCPU).contiguous().reshape({-1});require(t.scalar_type()==at::kLong,"expected int64");const auto* p=t.data_ptr<int64_t>();return IDs(p,p+t.numel());}
class Engine {
    torch::jit::Module model;
    c10::Device dev;
    Tensor k,v;
    int64_t length=0,cap;
    Tensor ids(const IDs& a){return at::tensor(a,at::TensorOptions().dtype(at::kLong)).to(dev);}
public:
    Engine(const std::string& path,const c10::Device& device,int64_t capacity):model(torch::jit::load(path,device)),dev(device),cap(capacity){
        model.eval();auto kv=model.get_method("cache")({capacity}).toTuple()->elements();k=kv[0].toTensor();v=kv[1].toTensor();
    }
    Tensor embed(const std::vector<Unit>& u){
        require(!u.empty(),"empty unit batch");
        bool singles=true;size_t wr=1,wm=1;IDs one;
        for(auto& z:u){require(!z.roots.empty()&&z.roots.size()+z.morphs.size()<=64,"slot budget");wr=std::max(wr,z.roots.size());wm=std::max(wm,z.morphs.size());singles&=z.roots.size()==1&&z.morphs.empty();one.push_back(z.roots[0]);}
        if(singles)return model.get_method("singleton")({ids(one)}).toTensor();
        IDs rr(u.size()*wr,0),mm(u.size()*wm,0),rl,ml;
        for(size_t j=0;j<u.size();++j){auto& z=u[j];std::copy(z.roots.begin(),z.roots.end(),rr.begin()+j*wr);std::copy(z.morphs.begin(),z.morphs.end(),mm.begin()+j*wm);rl.push_back(z.roots.size());ml.push_back(z.morphs.size());}
        return model.get_method("compose")({ids(rr).reshape({int64_t(u.size()),int64_t(wr)}),ids(rl),ids(mm).reshape({int64_t(u.size()),int64_t(wm)}),ids(ml)}).toTensor();
    }
    Tensor feed(const std::vector<Unit>& u){
        require(length+int64_t(u.size())<=cap,"context exhausted");require(length==0||u.size()==1,"incremental feed expects one unit");
        auto h=model.forward({embed(u),k,v,length}).toTensor();
        length+=u.size();return h.select(1,h.size(1)-1);
    }
    Unit predict(const Tensor& h,double t,int64_t topk){
        auto a=model.get_method("predict")({h,t,topk}).toTuple()->elements();
        // Join the two GPU outputs for one D2H instead of one transfer per head.
        auto r=a[0].toTensor();auto m=a[1].toTensor();auto all=cpu_ids(at::cat({r,m},0));auto n=r.numel();
        return Unit{IDs(all.begin(),all.begin()+n),IDs(all.begin()+n,all.end())};
    }
    void reset(){length=0;}
    int64_t positions()const{return length;}
};
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
int main(int argc,char** argv){
    try{
        if(argc<4){std::cerr<<"Usage: mercan-gulec MODEL.pt CODEC_ASSET_DIR_OR_SOCKET PROMPT [--units N] [--bytes N] [--temperature T] [--top-k K] [--seed N] [--device cuda:0|cpu] [--context N] [--ids 'SERIALIZED IDS'] [--trace FILE] [--warmup N] [--sdp flash|auto] [--jit-opt 0|1]\n";return 2;}
        std::string file=argv[1],socket=argv[2],prompt=argv[3],device="cuda:0",trace,preids,sdp="flash"; bool jit_opt=false;
        int64_t cap=4096,steps=128,target=0,seed=1234,topk=40,warm=4;double temp=0.;
        for(int i=4;i<argc;i++){std::string key=argv[i];require(i+1<argc,"missing argument");std::string val=argv[++i];
            if(key=="--units")steps=std::stoll(val);else if(key=="--bytes")target=std::stoll(val);else if(key=="--temperature")temp=std::stod(val);else if(key=="--top-k")topk=std::stoll(val);else if(key=="--seed")seed=std::stoll(val);else if(key=="--context")cap=std::stoll(val);else if(key=="--warmup")warm=std::stoll(val);else if(key=="--device")device=val;else if(key=="--trace")trace=val;else if(key=="--ids")preids=val;else if(key=="--sdp")sdp=val;else if(key=="--jit-opt")jit_opt=std::stoi(val)!=0;else throw std::runtime_error("bad argument "+key);
        }
        require(steps>0&&target>=0&&topk>0&&temp>=0&&std::isfinite(temp)&&warm>=0&&warm<=32,"invalid generation settings");
        at::set_num_threads(1);at::set_num_interop_threads(1);torch::jit::setGraphExecutorOptimize(jit_opt);
        require(sdp=="auto"||sdp=="flash","bad SDPA backend");
        if(device.rfind("cuda",0)==0&&sdp=="flash"){auto& ctx=at::globalContext();ctx.setSDPUseFlash(true);ctx.setSDPUseMath(false);ctx.setSDPUseMemEfficient(false);ctx.setSDPUseCuDNN(false);}
        c10::InferenceMode inference(true);at::manual_seed(seed);
        Codec codec(socket);
        auto units=parse(preids.empty()?codec.encode(prompt):parse_ids(preids));
        units.insert(units.begin(),Unit{{1},{}});
        require(int64_t(units.size())+steps<=cap,"context too short");
        auto load=Clock::now();Engine engine(file,c10::Device(device),cap);
        std::cerr<<"MODEL_LOAD_MS "<<ms(load)<<"\n";
        // Warm TorchScript/ATen dispatch on an independent cache; never reuse its tokens.
        if(warm){auto h=engine.feed(units);for(int i=0;i<warm;++i){auto z=engine.predict(h,temp,topk);if(i+1<warm)h=engine.feed({z});}engine.reset();}
        at::manual_seed(seed);
        std::ofstream tr;if(!trace.empty()){tr.open(trace);require(bool(tr),"trace open failed");}
        auto begin=Clock::now();auto h=engine.feed(units);(void)h.reshape({-1})[0].item<float>();double prefill_ms=ms(begin);std::string out;
        int64_t invalid=0,attempt=0,accepted=0,generated=0;double ttft=0.;
        auto decode=Clock::now();
        for(int64_t i=0;i<steps;++i){
            Unit z=engine.predict(h,temp,topk);
            attempt+=!z.morphs.empty();auto q=codec.decode(flatten(z));
            if(!q.first){require(!z.morphs.empty(),"surface realization failed");++invalid;z={IDs{z.roots[0]}, {}};q=codec.decode(flatten(z));require(q.first,"fallback realization failed");}
            else accepted+=!z.morphs.empty();
            if(tr)tr<<join(flatten(z))<<"\t"<<hex(q.second)<<"\n";
            out+=q.second;std::cout.write(q.second.data(),q.second.size());std::cout.flush();++generated;
            if(ttft==0.&&!q.second.empty())ttft=ms(begin);
            if((target&&int64_t(out.size())>=target)||i+1==steps)break;
            h=engine.feed({z});
        }
        auto elapsed=ms(decode);auto bpe=codec.count_bpe(out);
        std::cerr<<"RESULT units="<<generated<<" bytes="<<out.size()<<" bpe="<<bpe<<" decode_ms="<<elapsed<<" bytes_s="<<1000*out.size()/elapsed<<" bpe_s="<<1000*bpe/elapsed<<" ttft_ms="<<ttft<<" prefill_ms="<<prefill_ms<<" morph_attempt="<<attempt<<" morph_accepted="<<accepted<<" morph_invalid="<<invalid<<" prompt_positions="<<units.size()<<"\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}
}
