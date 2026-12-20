// Native lexical decode + Rust BPE/scan + in-process exact Zemberek JNI.
// Included AFTER Unit/parse/flatten helpers in inference.cpp.
#pragma once
#include <jni.h>
#include <dlfcn.h>
#include <unordered_map>
#include <utility>
#include <filesystem>
class Codec {
 struct Span {size_t a,b;std::string kind,mode;};
 struct Rune {uint32_t cp;size_t a,b;};
 using Range=std::pair<uint32_t,uint32_t>;
 void *rdl=nullptr,*jdl=nullptr,*rust=nullptr;
 using RustNew=void*(*)(const char*);using RustFn=char*(*)(void*,const unsigned char*,size_t);using RustFree=void(*)(char*);using RustDrop=void(*)(void*);
 RustFn rustenc=nullptr,rustscan=nullptr;RustFree rustfree=nullptr;RustDrop rustdrop=nullptr;
 JNIEnv* env=nullptr;JavaVM* jvm=nullptr;jclass cls=nullptr;jmethodID realize=nullptr,analyze=nullptr;
 std::vector<std::string> pieces,tags;std::vector<IDs> expansions,rules;std::vector<Range> alpha,word;
 std::unordered_map<std::string,int64_t> tag_id;std::unordered_map<std::string,std::pair<bool,std::string>> cache;
 static std::vector<std::string> split(const std::string& s,char sep='\t'){std::vector<std::string> v;size_t a=0;while(true){auto b=s.find(sep,a);v.push_back(s.substr(a,b-a));if(b==std::string::npos)break;a=b+1;}return v;}
 static std::string envvar(const char* key){auto p=std::getenv(key);if(!p||!*p)throw std::runtime_error(std::string("Missing ")+key);return p;}
 template<class T> static T sym(void* d,const char* n){auto s=dlsym(d,n);if(!s)throw std::runtime_error(std::string("Missing symbol ")+n);return reinterpret_cast<T>(s);}
 static void* open(const std::string& p){auto d=dlopen(p.c_str(),RTLD_NOW|RTLD_LOCAL);if(!d)throw std::runtime_error(dlerror());return d;}
 static bool utf8(const std::string& s,std::vector<Rune>& out){
  for(size_t i=0;i<s.size();){size_t a=i;unsigned char b=s[i++];uint32_t c=0;int n=0;
   if(b<128)c=b;else if(b>=0xc2&&b<=0xdf){c=b&31;n=1;}else if(b>=0xe0&&b<=0xef){c=b&15;n=2;}else if(b>=0xf0&&b<=0xf4){c=b&7;n=3;}else return false;
   for(int j=0;j<n;j++){if(i>=s.size())return false;unsigned char t=s[i++];if((t&192)!=128)return false;c=(c<<6)|(t&63);}
   if((n==2&&c<0x800)||(n==3&&c<0x10000)||c>0x10ffff||(c>=0xd800&&c<=0xdfff))return false;out.push_back({c,a,i});
  }return true;
 }
 static bool contains(const std::vector<Range>& v,uint32_t cp){auto it=std::upper_bound(v.begin(),v.end(),cp,[](uint32_t c,const Range& r){return c<r.first;});return it!=v.begin()&&cp<=(--it)->second;}
 bool isalpha(const std::string& s){std::vector<Rune> u;return utf8(s,u)&&!u.empty()&&std::all_of(u.begin(),u.end(),[&](auto z){return contains(alpha,z.cp);});}
 std::string call(RustFn f,const std::string& raw){auto p=f(rust,reinterpret_cast<const unsigned char*>(raw.data()),raw.size());require(p!=nullptr,"native Nedo operation failed");std::string s(p);rustfree(p);return s;}
 IDs lexenc(const std::string& s){auto ids=parse_ids(call(rustenc,s));for(auto i:ids)require(i>=3&&i<LEX,"native BPE ID");return ids;}
 std::string lexdec(const IDs& ids){std::string out;for(auto i:ids){require(i>=3&&i<LEX,"lexical ID");out+=pieces[i];}return out;}
 void jcheck(){if(env->ExceptionCheck()){env->ExceptionDescribe();env->ExceptionClear();throw std::runtime_error("Zemberek JNI exception");}}
 std::string jcall(jmethodID method,const std::string& s){
  // Payload is ASCII (hex UTF-8 + ASCII tag identifiers); JNI modified UTF8 is safe.
  auto a=env->NewStringUTF(s.c_str());jcheck();auto result=(jstring)env->CallStaticObjectMethod(cls,method,a);env->DeleteLocalRef(a);jcheck();require(result,"null JNI result");const char* chars=env->GetStringUTFChars(result,nullptr);jcheck();require(chars,"JNI chars");std::string r(chars);env->ReleaseStringUTFChars(result,chars);env->DeleteLocalRef(result);return r;
 }
 std::pair<bool,std::string> resolve(const Unit& u){
  auto raw=lexdec(u.roots);if(u.morphs.empty())return {true,raw};
  std::string prefix=raw.rfind(" ",0)==0?" ":"";auto stem=raw.substr(prefix.size());if(!isalpha(stem))return {false,{}};
  std::string key=hex(stem);size_t n=0;
  for(auto id:u.morphs){require(id>=0&&id<int64_t(expansions.size()),"morph ID");for(auto t:expansions[id]){key+='\t';key+=tags.at(t);++n;}}
  if(!n||n>64)return {false,{}};
  auto it=cache.find(key);if(it==cache.end()){
   auto x=jcall(realize,key);require(x=="INVALID"||x.rfind("OK ",0)==0,"JNI realization response");auto v=x=="INVALID"?std::make_pair(false,std::string{}):std::make_pair(true,unhex(x.substr(3)));
   if(cache.size()>=8192)cache.clear();it=cache.emplace(key,std::move(v)).first;
  }return it->second.first?std::make_pair(true,prefix+it->second.second):it->second;
 }
 IDs morph_bpe(IDs in){for(size_t k=0;k<rules.size();++k){IDs next;for(size_t i=0;i<in.size();){if(i+1<in.size()&&in[i]==rules[k][0]&&in[i+1]==rules[k][1]){next.push_back(tags.size()+k);i+=2;}else next.push_back(in[i++]);}in.swap(next);}return in;}
 void group(IDs& run,std::vector<Unit>& out){
  if(run.empty())return;
  auto raw=lexdec(run);std::vector<Rune> cs;
  if(!utf8(raw,cs)){for(auto i:run)out.push_back({{i},{}});run.clear();return;}
  std::vector<std::pair<size_t,size_t>> spans;
  for(size_t j=0;j<cs.size();){size_t start=j;if(cs[j].cp==32&&j+1<cs.size()&&contains(word,cs[j+1].cp))++j;
   if(!contains(word,cs[j].cp)){++j;continue;}
   while(j<cs.size()&&contains(word,cs[j].cp))++j;spans.push_back({cs[start].a,cs[j-1].b});
  }
  size_t j=0,p=0;int64_t last=-1;IDs pending;
  auto flush=[&]{if(!pending.empty()){out.push_back({pending,{}});pending.clear();}};
  for(auto i:run){size_t end=p+pieces[i].size();while(j<spans.size()&&spans[j].second<=p)++j;
   int64_t key=(j<spans.size()&&spans[j].first<=p&&end<=spans[j].second&&!pieces[i].empty())?int64_t(j):-1;
   if(key<0){flush();out.push_back({{i},{}});}else{if(key!=last)flush();pending.push_back(i);}last=key;p=end;
  }flush();run.clear();
 }
 public:
 explicit Codec(const std::string& path){
  std::ifstream f(path+"/pieces.tsv");std::string line;while(std::getline(f,line)){auto a=split(line);require(a.size()==2&&std::stoll(a[0])==int64_t(pieces.size()),"piece table");pieces.push_back(unhex(a[1]));}require(pieces.size()==LEX,"piece table size");
  std::ifstream m(path+"/morph.tsv");while(std::getline(m,line)){auto a=split(line);if(a[0]=="T"){tag_id[a[1]]=tags.size();tags.push_back(a[1]);}else{IDs ids;for(size_t j=1;j<a.size();++j)ids.push_back(std::stoll(a[j]));if(a[0]=="R"){require(ids.size()==2,"morph rule");rules.push_back(ids);}else if(a[0]=="E")expansions.push_back(ids);else throw std::runtime_error("morph asset");}}require(expansions.size()==MORPH,"morph table");
  std::ifstream u(path+"/unicode.tsv");while(std::getline(u,line)){auto a=split(line);(a[0]=="A"?alpha:word).emplace_back(std::stoul(a[1]),std::stoul(a[2]));}require(!alpha.empty()&&!word.empty(),"unicode asset");
  rdl=open(envvar("GULEC_NEDO_LIB"));rustenc=sym<RustFn>(rdl,"nedo_encode");rustscan=sym<RustFn>(rdl,"nedo_scan");rustfree=sym<RustFree>(rdl,"nedo_string_free");rustdrop=sym<RustDrop>(rdl,"nedo_drop");
  rust=sym<RustNew>(rdl,"nedo_new")((path+"/surface-vocab.bin").c_str());require(rust,"native tokenizer initialization failed");
  jdl=open(envvar("GULEC_JVM_LIB"));auto create=sym<jint(*)(JavaVM**,void**,void*)>(jdl,"JNI_CreateJavaVM");
  std::string cp="-Djava.class.path="+envvar("GULEC_JAVA_CLASSPATH"),mem="-Xmx3g",encoding="-Dfile.encoding=UTF-8";
  JavaVMOption opt[3]={{cp.data(),nullptr},{mem.data(),nullptr},{encoding.data(),nullptr}};JavaVMInitArgs args{};args.version=JNI_VERSION_1_8;args.nOptions=3;args.options=opt;args.ignoreUnrecognized=JNI_FALSE;
  require(create(&jvm,reinterpret_cast<void**>(&env),&args)==JNI_OK,"JVM init");
  auto local=env->FindClass("NativeMorph");jcheck();require(local,"NativeMorph class");cls=(jclass)env->NewGlobalRef(local);env->DeleteLocalRef(local);
  realize=env->GetStaticMethodID(cls,"realize","(Ljava/lang/String;)Ljava/lang/String;");jcheck();analyze=env->GetStaticMethodID(cls,"analyze","(Ljava/lang/String;)Ljava/lang/String;");jcheck();require(realize&&analyze,"JNI methods");
 }
 ~Codec(){if(rust)rustdrop(rust);if(env&&cls)env->DeleteGlobalRef(cls);/* JVM lifetime = process lifetime; no dlclose while JVM threads exist. */}
 std::pair<bool,std::string> decode(const IDs& ids){auto u=parse(ids);require(u.size()==1,"one unit expected");return resolve(u[0]);}
 IDs lexical_ids(const std::string& s){return lexenc(s);}
 int64_t count_bpe(const std::string& s){return lexenc(s).size();}
 IDs encode(const std::string& raw){
  std::vector<Span> spans;std::vector<Rune> chars;
  if(utf8(raw,chars)&&!raw.empty()){std::istringstream ss(call(rustscan,raw));std::string l;size_t p=0;while(std::getline(ss,l)){auto a=split(l);require(a.size()==4,"scan record");Span z{size_t(std::stoull(a[0])),size_t(std::stoull(a[1])),a[2],a[3]};require(z.a==p&&z.b>z.a&&z.b<=raw.size(),"scan coverage");p=z.b;spans.push_back(z);}require(p==raw.size(),"scan coverage");}
  std::vector<std::vector<std::string>> rows(spans.size());std::vector<size_t> segment;
  auto flush=[&]{if(segment.empty())return;std::string req;for(auto i:segment){if(!req.empty())req+='\t';req+=hex(raw.substr(spans[i].a,spans[i].b-spans[i].a));}
   std::istringstream r(jcall(analyze,req));std::string line;for(auto i:segment){require(bool(std::getline(r,line)),"short analysis");rows[i]=split(line);}require(!std::getline(r,line),"extra analysis");segment.clear();};
  bool candidate=std::any_of(spans.begin(),spans.end(),[](auto s){return s.kind=="Word"&&s.mode=="Turkish";});
  if(candidate)for(size_t i=0;i<spans.size();++i){auto z=spans[i];auto s=raw.substr(z.a,z.b-z.a);if(z.kind=="LineBreak"){flush();continue;}if(z.kind=="Whitespace"||s.empty())continue;segment.push_back(i);if(segment.size()>=512||(z.kind=="Punctuation"&&(s=="."||s=="!"||s=="?"||s=="..."||s=="…")))flush();}
  flush();size_t last=0;IDs run;std::vector<Unit> result;
  auto surface=[&](const std::string& x){auto a=lexenc(x);run.insert(run.end(),a.begin(),a.end());};
  for(size_t i=0;i<spans.size();++i){auto z=spans[i];auto& a=rows[i];if(z.kind!="Word"||z.mode!="Turkish"||a.size()<2||a[0]=="-")continue;auto stem=unhex(a[0]);auto observed=raw.substr(z.a,z.b-z.a);if(stem.empty()||observed.rfind(stem,0)!=0)continue;
   IDs tagids;bool known=true;for(size_t j=1;j<a.size();++j){auto it=tag_id.find(a[j]);if(it==tag_id.end()){known=false;break;}tagids.push_back(it->second);}if(!known)continue;
   size_t begin=z.a;if(z.a>last&&raw[z.a-1]==' '&&(z.a<2||std::string(" \t\r\n").find(raw[z.a-2])==std::string::npos))--begin;
   if(begin>last)surface(raw.substr(last,begin-last));
   Unit u{lexenc(raw.substr(begin,z.a-begin)+stem),morph_bpe(tagids)};
   auto actual=raw.substr(begin,z.b-begin);
   auto q=resolve(u);if(q.first&&q.second==actual){group(run,result);result.push_back(u);}else surface(actual);last=z.b;
  }
  if(last<raw.size())surface(raw.substr(last));group(run,result);
  IDs ids;std::string reconstructed;for(auto& z:result){auto a=flatten(z);ids.insert(ids.end(),a.begin(),a.end());auto p=resolve(z);require(p.first,"prompt realization");reconstructed+=p.second;}require(reconstructed==raw,"native prompt roundtrip");return ids;
 }
};
