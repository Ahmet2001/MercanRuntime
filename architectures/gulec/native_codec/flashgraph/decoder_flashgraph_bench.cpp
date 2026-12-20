#include <torch/script.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <memory>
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
static constexpr int64_t LEX=32000, MORPH=337, START=LEX+MORPH, END=START+1;
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static std::string hex(const std::string& s){const char* h="0123456789abcdef";std::string o;for(unsigned char c:s){o+=h[c>>4];o+=h[c&15];}return o;}
static std::string unhex(const std::string& s){require(s.size()%2==0,"invalid hex");std::string o;for(size_t i=0;i<s.size();i+=2){auto d=[](char c)->int{if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("invalid hex");};o+=char(d(s[i])*16+d(s[i+1]));}return o;}
static IDs parse_ids(const std::string& s){std::istringstream is(s);IDs a;int64_t x;while(is>>x)a.push_back(x);require(is.eof(),"bad ids");return a;}
static std::string join(const IDs& ids){std::string s;for(auto x:ids){if(!s.empty())s+=' ';s+=std::to_string(x);}return s;}
static std::vector<Unit> parse(const IDs& a){
    std::vector<Unit> u;size_t i=0;
    while(i<a.size()){
        auto t=a[i++];if(t>=3&&t<LEX){u.push_back({{t},{}});continue;}
        require(t==START,"bad program start");
        Unit z;while(i<a.size()&&a[i]>=3&&a[i]<LEX)z.roots.push_back(a[i++]);
        while(i<a.size()&&a[i]>=LEX&&a[i]<START)z.morphs.push_back(a[i++]-LEX);
        require(!z.roots.empty()&&z.roots.size()+z.morphs.size()<=64&&i<a.size()&&a[i++]==END,"bad program");
        require(z.roots.size()>1||!z.morphs.empty(),"noncanonical singleton");u.push_back(std::move(z));
    }return u;
}
static IDs flatten(const Unit& u){
    require(!u.roots.empty()&&u.roots.size()+u.morphs.size()<=64,"invalid slot count");
    for(auto x:u.roots)require(x>=3&&x<LEX,"invalid root id");
    for(auto x:u.morphs)require(x>=0&&x<MORPH,"invalid morph id");
    if(u.roots.size()==1&&u.morphs.empty())return u.roots;
    IDs a;a.reserve(u.roots.size()+u.morphs.size()+2);a.push_back(START);a.insert(a.end(),u.roots.begin(),u.roots.end());for(auto x:u.morphs)a.push_back(x+LEX);a.push_back(END);return a;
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
    bool packed_embed=false; std::string head="predict";
    std::unique_ptr<at::cuda::CUDAGraph> graph; Tensor static_x,static_pos,static_h;
    Tensor ids(const IDs& a){return at::tensor(a,at::TensorOptions().dtype(at::kLong)).to(dev);}
public:
    Engine(const std::string& path,const c10::Device& device,int64_t capacity,bool packed=false):model(torch::jit::load(path,device)),dev(device),cap(capacity),packed_embed(packed){
        model.eval();auto kv=model.get_method("cache")({capacity}).toTuple()->elements();k=kv[0].toTensor();v=kv[1].toTensor();
    }
    Tensor embed(const std::vector<Unit>& u){
        require(!u.empty(),"empty unit batch");
        bool singles=true;size_t wr=1,wm=1;IDs one;
        for(auto& z:u){require(!z.roots.empty()&&z.roots.size()+z.morphs.size()<=64,"slot budget");wr=std::max(wr,z.roots.size());wm=std::max(wm,z.morphs.size());singles&=z.roots.size()==1&&z.morphs.empty();one.push_back(z.roots[0]);}
        if(singles)return model.get_method("singleton")({ids(one)}).toTensor();
        IDs rr(u.size()*wr,0),mm(u.size()*wm,0),rl,ml;
        for(size_t j=0;j<u.size();++j){auto& z=u[j];std::copy(z.roots.begin(),z.roots.end(),rr.begin()+j*wr);std::copy(z.morphs.begin(),z.morphs.end(),mm.begin()+j*wm);rl.push_back(z.roots.size());ml.push_back(z.morphs.size());}
        if(packed_embed){
            IDs all;all.reserve(rr.size()+rl.size()+mm.size()+ml.size());
            all.insert(all.end(),rr.begin(),rr.end());all.insert(all.end(),rl.begin(),rl.end());all.insert(all.end(),mm.begin(),mm.end());all.insert(all.end(),ml.begin(),ml.end());
            auto x=ids(all);int64_t a=rr.size(),b=rl.size(),c=mm.size(),d=ml.size();
            return model.get_method("compose")({x.narrow(0,0,a).reshape({int64_t(u.size()),int64_t(wr)}),x.narrow(0,a,b),x.narrow(0,a+b,c).reshape({int64_t(u.size()),int64_t(wm)}),x.narrow(0,a+b+c,d)}).toTensor();
        }
        return model.get_method("compose")({ids(rr).reshape({int64_t(u.size()),int64_t(wr)}),ids(rl),ids(mm).reshape({int64_t(u.size()),int64_t(wm)}),ids(ml)}).toTensor();
    }
    void prepare_graph(){
        require(dev.is_cuda(),"CUDA graph requires CUDA");
        auto t0=std::chrono::steady_clock::now();
        k.zero_();v.zero_();c10::cuda::getCurrentCUDAStream(dev.index()).synchronize();
        auto stream=c10::cuda::getStreamFromPool(false,dev.index());
        {
            c10::cuda::CUDAStreamGuard guard(stream);
            static_x=embed({Unit{{1},{}}}).clone();
            static_pos=at::zeros({1},at::TensorOptions().dtype(at::kLong).device(dev));
            for(int j=0;j<4;++j)static_h=model.get_method("graph_step")({static_x,k,v,static_pos}).toTensor();
            stream.synchronize();
            graph=std::make_unique<at::cuda::CUDAGraph>();
            graph->capture_begin();
            static_h=model.get_method("graph_step")({static_x,k,v,static_pos}).toTensor();
            graph->capture_end();
            stream.synchronize();
        }
        std::cout<<"CAPTURE_MS "<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()<<std::endl;
    }
    Tensor feed(const std::vector<Unit>& u){
        require(length+int64_t(u.size())<=cap,"context exhausted");require(length==0||u.size()==1,"incremental feed expects one unit");
        if(graph&&length>0&&length<256){
            static_x.copy_(embed(u));static_pos.fill_(length);graph->replay();length+=u.size();return static_h.select(1,0);
        }
        auto h=model.forward({embed(u),k,v,length}).toTensor();
        length+=u.size();return h.select(1,h.size(1)-1);
    }
    Unit predict(const Tensor& h,double t,int64_t topk){
        auto a=model.get_method(head)({h,t,topk}).toTuple()->elements();
        // Join the two GPU outputs for one D2H instead of one transfer per head.
        auto r=a[0].toTensor();auto m=a[1].toTensor();auto all=cpu_ids(at::cat({r,m},0));auto n=r.numel();
        return Unit{IDs(all.begin(),all.begin()+n),IDs(all.begin()+n,all.end())};
    }
    void reset(){length=0;}
    void set_head(const std::string& name){head=name;}
    int64_t positions()const{return length;}
};
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}

struct Prompt { int idx; std::string bytes; std::vector<Unit> t,g; };
static std::string render(Codec& c,const std::vector<Unit>& u){std::string s;for(auto& z:u){auto q=c.decode(flatten(z));require(q.first,"prompt decode");s+=q.second;}return s;}
int main(int argc,char** argv){try{
 require(argc==10,"Usage: graph-bench G.pt T.pt CODEC_ASSETS prompts.tsv parity.tsv trace.tsv OPT.pt GGRAPH.pt TGRAPH.pt");
 at::set_num_threads(1);at::set_num_interop_threads(1);torch::jit::setGraphExecutorOptimize(false);
 auto& ctx=at::globalContext();ctx.setSDPUseFlash(true);ctx.setSDPUseMath(true);ctx.setSDPUseMemEfficient(true);ctx.setSDPUseCuDNN(false);
 c10::InferenceMode guard(true); Codec codec(argv[3]);std::ifstream f(argv[4]);require(bool(f),"prompt file");std::vector<Prompt> prompts;std::string line;
 while(std::getline(f,line)){std::istringstream st(line);std::string i,h,t,g;std::getline(st,i,'\t');std::getline(st,h,'\t');std::getline(st,t,'\t');std::getline(st,g,'\t');Prompt p{std::stoi(i),unhex(h),parse(parse_ids(t)),parse(parse_ids(g))};require(render(codec,p.t)==p.bytes&&render(codec,p.g)==p.bytes,"prompt bytes mismatch");p.t.insert(p.t.begin(),Unit{{1},{}});p.g.insert(p.g.begin(),Unit{{1},{}});prompts.push_back(std::move(p));}
 require(prompts.size()==6,"six prompts required");
 #ifdef GULEC_INPROCESS_CODEC
 std::ifstream checks(argv[5]);require(bool(checks),"parity file");int count=0;
 while(std::getline(checks,line)){
  std::istringstream st(line);std::string raw,g,t;std::getline(st,raw,'\t');std::getline(st,g,'\t');std::getline(st,t,'\t');
  auto bytes=unhex(raw);auto actual=codec.encode(bytes);auto expected=parse_ids(g);
  if(actual!=expected){std::cerr<<"PROMPT_MISMATCH "<<raw<<" expected "<<g<<" actual "<<join(actual)<<std::endl;throw std::runtime_error("prompt parity");}
  require(codec.lexical_ids(bytes)==parse_ids(t),"BPE parity");++count;
 }
 std::cout<<"PROMPT_PARITY "<<count<<"/"<<count<<std::endl;
 std::ifstream traces(argv[6]);require(bool(traces),"trace file");int ntrace=0,nunit=0;
 while(std::getline(traces,line)){
  auto tab=line.find('\t');require(tab!=std::string::npos,"trace");std::string expected=unhex(line.substr(0,tab)),actual;
  std::istringstream ts(line.substr(tab+1));std::string unit;while(std::getline(ts,unit,';')){if(unit.empty())continue;auto q=codec.decode(parse_ids(unit));require(q.first,"historical unit failed");actual+=q.second;++nunit;}
  require(actual==expected,"historical trace output mismatch");++ntrace;
 }
 std::cout<<"TRACE_PARITY "<<ntrace<<"/"<<ntrace<<" units="<<nunit<<std::endl;
 #endif

 // Add six distinct question-style Turkish prompts; both models receive same bytes.
 std::vector<std::string> extra={
  "Türkiye'de farklı bölgelerde yetiştirilen tarım ürünlerinin dağılımı iklim, toprak ve yükselti gibi koşullara göre değişebilir. Karadeniz kıyılarında bol yağış görülürken İç Anadolu'da karasal iklim belirgindir. Bu bilgilerden yola çıkarak iklimin tarım üzerindeki etkisini açıklayabilir misin?",
  "Bir öğrenci bir deneyde bitkilerin büyümesini araştırıyor. İki bitkiye aynı miktarda su veriyor ancak birini güneş ışığına, diğerini daha karanlık bir ortama yerleştiriyor. Deneyin bağımsız değişkeni nedir ve ölçümlerin daha güvenilir olması için ne yapılabilir?",
  "Okul kütüphanesinde öğrenciler farklı konularda kitaplar okuyarak yeni bilgiler edinirler. Bazı öğrenciler romanları tercih ederken bazıları bilimsel içerikli kitapları daha ilgi çekici bulur. Bir okuma alışkanlığı kazanmak isteyen bir öğrenciye hangi öneriler verilebilir?",
  "Yazılım geliştirirken bir programın doğru çalışması kadar kaynakları verimli kullanması da önemlidir. Büyük veri kümelerinde aynı işlemin tekrar tekrar yapılması gereksiz zaman kaybına yol açabilir. Önbellek kullanımının bir programın performansına katkısını açıkla.",
  "İstanbul'un tarihi yapıları ve kültürel çeşitliliği şehrin farklı dönemlerden izler taşımasını sağlar. Tarihi yapıların gelecek nesillere aktarılması için bakım ve koruma çalışmaları yürütülür. Tarihi eserlerin korunması neden önemlidir?",
  "Bir yolcu tren istasyonuna gitmek için evinden çıktıktan sonra önce otobüse biniyor ve ardından kısa bir mesafe yürüyor. Yolculuk sırasında bekleme ve aktarma sürelerini de dikkate alması gerekiyor. Bir yolculuğun toplam süresi nasıl hesaplanabilir?"
 };
 for(auto& raw:extra){Prompt p{int(prompts.size()),raw,parse(codec.lexical_ids(raw)),parse(codec.encode(raw))};require(render(codec,p.t)==raw&&render(codec,p.g)==raw,"extra prompt roundtrip");p.t.insert(p.t.begin(),Unit{{1},{}});p.g.insert(p.g.begin(),Unit{{1},{}});prompts.push_back(std::move(p));}
 require(prompts.size()==12,"12 prompts expected");
 Engine g(argv[7],c10::Device("cuda:0"),512,true),t(argv[2],c10::Device("cuda:0"),512),gg(argv[8],c10::Device("cuda:0"),512,true),tg(argv[9],c10::Device("cuda:0"),512);
 g.set_head("predict_table"); gg.prepare_graph();tg.prepare_graph();
 const std::vector<std::string> labels={"g_base","t_base","g_graph","t_graph"};
 for(int mode=0;mode<2;++mode)for(int rep=0;rep<2;++rep)for(auto& p:prompts)for(int side=0;side<4;++side){
  int idx=(side+p.idx+rep+mode)%4;auto label=labels[idx];bool isg=idx%2==0;Engine& e=idx==0?g:(idx==1?t:(idx==2?gg:tg));auto& u=isg?p.g:p.t;
  double temp=mode?.8:0.;int seed=800+p.idx+rep*100;at::manual_seed(seed);
  e.reset();auto h=e.feed(u);
  for(int w=0;w<12;++w){auto z=e.predict(h,temp,40);if(w<11)h=e.feed({z});}
  e.reset();at::manual_seed(seed);
  auto begin=Clock::now();h=e.feed(u);(void)h.reshape({-1})[0].item<float>();double pre=ms(begin),ttft=0.;
  int64_t invalid=0,attempt=0,accepted=0,generated=0;std::string out,trace;auto dec=Clock::now();
  for(int j=0;j<384&&e.positions()<512;++j){
   auto z=e.predict(h,temp,40);attempt+=!z.morphs.empty();auto q=codec.decode(flatten(z));
   if(!q.first){require(isg&&!z.morphs.empty(),"surface failed");++invalid;z={IDs{z.roots[0]}, {}};q=codec.decode(flatten(z));require(q.first,"fallback failed");}else accepted+=!z.morphs.empty();
   out+=q.second;trace+=join(flatten(z))+";";++generated;if(ttft==0.&&!q.second.empty())ttft=ms(begin);
   if(out.size()>=256||e.positions()+1>=512)break;h=e.feed({z});
  }
  double elapsed=ms(dec);auto bpe=codec.count_bpe(out);
  require(out.size()>=256,"byte target not reached");
  std::cout<<"TRIAL\t"<<label<<"\t"<<(mode?"sample":"greedy")<<"\t"<<rep<<"\t"<<p.idx<<"\t"<<out.size()<<"\t"<<bpe<<"\t"<<generated<<"\t"<<elapsed<<"\t"<<ttft<<"\t"<<pre<<"\t"<<u.size()<<"\t"<<attempt<<"\t"<<accepted<<"\t"<<invalid<<"\t"<<hex(out)<<"\t"<<trace<<std::endl;
 }
 return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
