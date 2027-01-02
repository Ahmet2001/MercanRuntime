#include "model.hpp"
static Input input(const Map& pack,int i,bool n) {
    Input out;
    std::string p="b"+std::to_string(i)+(n?"_native_":"_bpe_");
    for(auto k:{"pos","cu"})out.a.emplace(k,pack.at(p+k));
    if(n)for(auto k:{"root_ids","root_off","morph_ids","morph_off","lexical_inverse"})out.a.emplace(k,pack.at(p+k));
    else out.a.emplace("ids",pack.at(p+"ids"));
    out.len=pack.at(p+"maxlen").item<int64_t>();
    out.gold=pack.at(p+"gold");out.hidden=pack.at(p+"hidden");return out;
}
static double rel(const Tensor& a,const Tensor& b){return (a-b).norm().item<double>()/std::max(1e-12,b.norm().item<double>());}
static double timeit(const Net& net,const Input& src,bool transfer){
    gpu_sync();auto start=Clock::now();
    auto y=transfer?net.run(src.device()).cpu():net.run(src);
    gpu_sync();return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
static double pct(std::vector<double> a,double p){std::sort(a.begin(),a.end());return a[std::min(a.size()-1,size_t(std::ceil(p*a.size())-1))];}
int main(int argc,char**argv){
    TORCH_CHECK(argc==2,"usage: mercan-encoder-bench <result dir>");
    c10::InferenceMode guard;
    std::string dir=argv[1];auto pack=load(dir+"/fixtures.pt");
    Net bpe(dir+"/bpe_weights.pt",false),native(dir+"/native_weights.pt",true);
    std::ifstream f(dir+"/meta.tsv");int i,docs,bytes,bpe_count,bp,np;
    std::cout<<std::setprecision(9);
    while(f>>i>>docs>>bytes>>bpe_count>>bp>>np){
        Input host[2]={input(pack,i,false),input(pack,i,true)};
        Input gpu[2]={host[0].device(),host[1].device()};
        const Net* models[2]={&bpe,&native};
        double pe[2],he[2];
        for(int j=0;j<2;j++){
            auto h=models[j]->hidden(gpu[j]);
            auto y=models[j]->pool(h,gpu[j]).cpu();
            auto idx=at::tensor(std::vector<int64_t>{0,h.size(0)/2,h.size(0)-1},at::TensorOptions().dtype(at::kLong)).to(at::kCUDA);
            auto check=h.index_select(0,idx).cpu();
            pe[j]=rel(y,host[j].gold);he[j]=rel(check,host[j].hidden);
            std::cout<<"PARITY "<<i<<" "<<j<<" "<<pe[j]<<" "<<he[j]<<std::endl;
            TORCH_CHECK(at::isfinite(y).all().item<bool>()&&at::isfinite(check).all().item<bool>()&&pe[j]<.015&&he[j]<.025,"Encoder parity gate failed");
            for(int k=0;k<4;k++)models[j]->run(gpu[j]);
        }
        gpu_sync();
        std::vector<double> r[2],t[2];
        for(int k=0;k<20;k++)for(int s=0;s<2;s++){
            int j=(s+k)%2;
            r[j].push_back(timeit(*models[j],gpu[j],false));
            t[j].push_back(timeit(*models[j],host[j],true));
        }
        std::cout<<"ROW "<<i<<" "<<docs<<" "<<bytes<<" "<<bpe_count<<" "<<bp<<" "<<np;
        for(int j=0;j<2;j++){
            std::cout<<" "<<pct(r[j],.5)<<" "<<pct(r[j],.95)<<" "<<pct(t[j],.5)<<" "<<pct(t[j],.95)<<" "<<pe[j]<<" "<<he[j];
        }
        std::cout<<std::endl;
    }
    std::cout<<"NATIVE_ENCODER_BENCH_COMPLETE"<<std::endl;
}
