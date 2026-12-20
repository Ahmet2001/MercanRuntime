#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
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

#include "jvmless_codec.hpp"
using Clock=std::chrono::steady_clock;
int main(int argc,char** argv) {
 try {
  require(argc==4,"usage: codec-regression assets parity.tsv trace.tsv");
  auto init=Clock::now();Codec c(argv[1]); auto init_ms=std::chrono::duration<double,std::milli>(Clock::now()-init).count();
  std::ifstream f(argv[2]); require(bool(f),"missing parity file");std::string l;
  int total=0,ok=0;size_t bytes=0;double enc_ms=0;std::vector<std::string> docs;
  while(std::getline(f,l)){
    ++total;std::istringstream s(l);std::string h,g,t;std::getline(s,h,'\t');std::getline(s,g,'\t');std::getline(s,t,'\t');
    auto raw=unhex(h);bytes+=raw.size();docs.push_back(raw);
    try {
      auto start=Clock::now(); auto a=c.encode(raw);
      enc_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
      auto b=c.lexical_ids(raw);std::string decoded;
      for(const auto& u:parse(a)){auto q=c.decode(flatten(u));require(q.first,"invalid decoded unit");decoded+=q.second;}
      if(a==parse_ids(g)&&b==parse_ids(t)&&decoded==raw)++ok;
      else std::cout<<"MISMATCH\t"<<total<<"\t"<<h<<"\t"<<g<<"\t"<<join(a)<<"\t"<<(b==parse_ids(t))<<"\t"<<(decoded==raw)<<std::endl;
    } catch (const std::exception& e) {std::cout<<"CASE_ERROR\t"<<total<<"\t"<<e.what()<<std::endl;}
  }
  std::cout<<"RESULT cases="<<total<<" passed="<<ok<<" bytes="<<bytes<<" init_ms="<<init_ms<<" encode_ms="<<enc_ms<<std::endl;
  std::ifstream traces(argv[3]);require(bool(traces),"missing historical trace file");int nt=0,nt_ok=0;size_t nu=0;
  while(std::getline(traces,l)){
    ++nt;try{auto tab=l.find('\t');require(tab!=std::string::npos,"trace line");auto expected=unhex(l.substr(0,tab));std::istringstream ts(l.substr(tab+1));std::string item,actual;bool valid=true;while(std::getline(ts,item,';')){if(item.empty())continue;++nu;auto q=c.decode(parse_ids(item));if(!q.first){valid=false;break;}actual+=q.second;}if(valid&&actual==expected)++nt_ok;else std::cout<<"TRACE_MISMATCH "<<nt<<std::endl;}catch(const std::exception& e){std::cout<<"TRACE_ERROR "<<nt<<" "<<e.what()<<std::endl;}
  }
  std::cout<<"TRACE_RESULT passed="<<nt_ok<<" total="<<nt<<" units_checked="<<nu<<std::endl;
  if(total<200||ok!=total||nt!=48||nt_ok!=nt)return 1;
  auto start=Clock::now();size_t checksum=0;
  for(const auto& raw:docs)checksum+=c.encode(raw).size();
  std::cout<<"WARM_ENCODE_MS "<<std::chrono::duration<double,std::milli>(Clock::now()-start).count()<<" checksum="<<checksum<<std::endl;
  return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}
}
