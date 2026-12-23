#include "mercan.h"
#include "mercan_arch.h"
#include "mercan_graph.h"
#include "mercan_kv.h"
#include "mercan_plugin.h"
#include "mercan_tensor.h"
#include "mercan_tokenizer.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

static constexpr const char * VERSION = "0.4.0";

static void die(const std::string & message) {
    std::cerr << "mercan: " << message << "\n";
    std::exit(1);
}

#ifdef _WIN32
static std::string utf8(const wchar_t * s) {
    if (!s || !*s) return {};
    const int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, s, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 0) die("invalid Unicode argument");
    std::string result(static_cast<size_t>(n), '\0');
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, s, -1, result.data(), n, nullptr, nullptr))
        die("Unicode argument conversion failed");
    result.pop_back();
    return result;
}
static std::wstring wide(const std::string & s) {
    if (s.empty()) return {};
    const int n=MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,s.c_str(),-1,nullptr,0);
    if(n<=0) die("invalid UTF-8 path");
    std::wstring result(static_cast<size_t>(n),L'\0');
    if(!MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.c_str(),-1,result.data(),n))
        die("UTF-8 path conversion failed");
    result.pop_back();
    return result;
}
static std::string env_utf8(const char * name) {
    return utf8(_wgetenv(wide(name).c_str()));
}
struct win_handle {
    HANDLE h = INVALID_HANDLE_VALUE;
    win_handle() = default;
    explicit win_handle(HANDLE x):h(x){}
    win_handle(const win_handle&)=delete;
    win_handle& operator=(const win_handle&)=delete;
    ~win_handle(){close();}
    bool valid() const {return h!=nullptr && h!=INVALID_HANDLE_VALUE;}
    void close(){if(valid())CloseHandle(h);h=INVALID_HANDLE_VALUE;}
};
static std::wstring curl_path() {
    wchar_t dir[MAX_PATH+1]{};
    const UINT n=GetSystemDirectoryW(dir,MAX_PATH+1);
    if(!n || n>MAX_PATH) die("cannot locate Windows system directory");
    return std::wstring(dir,n)+L"\\curl.exe";
}
// No shell expansion. Quote arguments according to the Windows CRT parser.
static std::wstring win_arg(const std::wstring & s) {
    std::wstring out=L"\"";size_t backslashes=0;
    for(auto c:s){
        if(c==L'\\'){++backslashes;continue;}
        if(c==L'"'){out.append(backslashes*2+1,L'\\');out+=c;}
        else {out.append(backslashes,L'\\');out+=c;}
        backslashes=0;
    }
    out.append(backslashes*2,L'\\');out+=L'"';return out;
}
static std::wstring curl_command(const std::wstring& exe,const std::vector<std::wstring>& args){
    std::wstring result=win_arg(exe);
    for(const auto& arg:args)result+=L" "+win_arg(arg);
    return result;
}
// Restrict inherited handles to the three intended streams (not other open
// model files or process handles). Credentials are piped, never in argv.
static bool start_curl(const std::vector<std::wstring>& args,HANDLE input,HANDLE output,HANDLE errors,PROCESS_INFORMATION& pi){
    const auto exe=curl_path();auto command=curl_command(exe,args);
    SIZE_T size=0;InitializeProcThreadAttributeList(nullptr,1,0,&size);
    if(!size)return false;
    std::vector<unsigned char> storage(size);
    auto attrs=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if(!InitializeProcThreadAttributeList(attrs,1,0,&size))return false;
    HANDLE handles[]={input,output,errors};
    const bool updated=UpdateProcThreadAttribute(attrs,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,handles,sizeof(handles),nullptr,nullptr)!=FALSE;
    STARTUPINFOEXW startup{};startup.StartupInfo.cb=sizeof(startup);
    startup.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput=input;startup.StartupInfo.hStdOutput=output;startup.StartupInfo.hStdError=errors;startup.lpAttributeList=attrs;
    const bool ok=updated&&CreateProcessW(exe.c_str(),command.data(),nullptr,nullptr,TRUE,
       EXTENDED_STARTUPINFO_PRESENT|CREATE_NO_WINDOW,nullptr,nullptr,&startup.StartupInfo,&pi)!=FALSE;
    DeleteProcThreadAttributeList(attrs);return ok;
}
static bool inheritable_stderr(win_handle& h, SECURITY_ATTRIBUTES& sa){
    auto source=GetStdHandle(STD_ERROR_HANDLE);
    if(source&&source!=INVALID_HANDLE_VALUE&&DuplicateHandle(GetCurrentProcess(),source,GetCurrentProcess(),&h.h,0,TRUE,DUPLICATE_SAME_ACCESS))return true;
    h.h=CreateFileW(L"NUL",GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);return h.valid();
}
static int download_windows(const std::string& url,const fs::path& tmp,const std::string& token){
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    win_handle read_end,write_end,errors;
    if(!CreatePipe(&read_end.h,&write_end.h,&sa,0)||
       !SetHandleInformation(write_end.h,HANDLE_FLAG_INHERIT,0)||!inheritable_stderr(errors,sa))return -1;
    win_handle output(CreateFileW(tmp.c_str(),GENERIC_WRITE,FILE_SHARE_READ,&sa,CREATE_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr));
    if(!output.valid())return -1;
    std::vector<std::wstring> args={L"-q",L"-fL",L"--retry",L"3",L"--connect-timeout",L"20",L"--output",L"-"};
    if(!token.empty()){args.push_back(L"--config");args.push_back(L"-");}
    args.push_back(wide(url));PROCESS_INFORMATION pi{};
    if(!start_curl(args,read_end.h,output.h,errors.h,pi))return -1;
    win_handle process(pi.hProcess),thread(pi.hThread);read_end.close();
    bool ok=true;
    if(!token.empty()){
        const std::string config="header = \"Authorization: Bearer "+token+"\"\n";
        DWORD written=0;ok=WriteFile(write_end.h,config.data(),static_cast<DWORD>(config.size()),&written,nullptr)&&written==config.size();
    }
    write_end.close();output.close();
    DWORD status=1;
    if(WaitForSingleObject(process.h,INFINITE)!=WAIT_OBJECT_0||!GetExitCodeProcess(process.h,&status))return -1;
    return ok&&status==0?0:-1;
}
// Legacy web search uses the same shell-free launcher on Windows.
static std::string http_get_windows(const std::string& url){
    SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
    win_handle read_end,write_end;
    win_handle input(CreateFileW(L"NUL",GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr));
    win_handle errors(CreateFileW(L"NUL",GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,&sa,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr));
    if(!input.valid()||!errors.valid()||!CreatePipe(&read_end.h,&write_end.h,&sa,0)||
       !SetHandleInformation(read_end.h,HANDLE_FLAG_INHERIT,0))return {};
    PROCESS_INFORMATION pi{};
    if(!start_curl({L"-q",L"-sL",L"--max-time",L"15",L"-A",L"Mozilla/5.0",L"--",wide(url)},input.h,write_end.h,errors.h,pi))return {};
    win_handle process(pi.hProcess),thread(pi.hThread);write_end.close();
    std::string out;char buf[4096];DWORD n=0;constexpr size_t cap=2*1024*1024;
    while(out.size()<cap&&ReadFile(read_end.h,buf,sizeof(buf),&n,nullptr)&&n)
        out.append(buf,std::min<size_t>(n,cap-out.size()));
    read_end.close();WaitForSingleObject(process.h,INFINITE);return out;
}
#else
static std::string env_utf8(const char *name){const char*p=std::getenv(name);return p?p:"";}
#endif

static fs::path home_directory(){
#ifdef _WIN32
    const auto profile=env_utf8("USERPROFILE");
    if(!profile.empty())return fs::u8path(profile);
#endif
    const auto home=env_utf8("HOME");
    return home.empty()?fs::path{}:fs::u8path(home);
}
static fs::path cache_root() {
    const auto cache=env_utf8("MERCAN_CACHE");
    if(!cache.empty())return fs::u8path(cache);
    const auto xdg=env_utf8("XDG_CACHE_HOME");
    if(!xdg.empty())return fs::u8path(xdg)/"mercan";
    const auto home=home_directory();
    if(!home.empty())return home/".cache"/"mercan";
    return ".mercan-cache";
}

static bool safe_hf_component(const std::string & s, bool allow_slash) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.') continue;
        if (allow_slash && c == '/') continue;
        return false;
    }
    return true;
}

static std::string shell_quote(const std::string & s);

// HF_TOKEN takes precedence over the Hugging Face CLI's cached token.
// Never put a bearer credential on the curl command line or print it.
static std::string hf_token() {
    if (const char * t = std::getenv("HF_TOKEN"); t && *t) return t;
    if (const char * disabled = std::getenv("HF_HUB_DISABLE_IMPLICIT_TOKEN");
        disabled && std::string(disabled) == "1") return {};
    fs::path path;
    if (const auto p=env_utf8("HF_TOKEN_PATH"); !p.empty()) path=fs::u8path(p);
    else if (const auto p=env_utf8("HF_HOME"); !p.empty()) path=fs::u8path(p)/"token";
    else if (const auto p=env_utf8("XDG_CACHE_HOME"); !p.empty()) path=fs::u8path(p)/"huggingface/token";
    else if (const auto home=home_directory(); !home.empty()) path=home/".cache/huggingface/token";
    if (path.empty()) return {};
    std::ifstream in(path);
    std::string token;
    if (in) in >> token;
    return token;
}
static int hf_download(const std::string & url, const fs::path & tmp) {
    const std::string token = hf_token();
    if (token.size() > 4096 || !std::all_of(token.begin(), token.end(), [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               (c >= '0' && c <= '9') || c == '_' || c == '-';
    })) die("invalid Hugging Face token; use hf auth login or HF_TOKEN");
#ifdef _WIN32
    return download_windows(url,tmp,token);
#else
    const std::string cmd = "curl -q -fL --retry 3 --connect-timeout 20 -o " +
        shell_quote(tmp.string()) + " " + shell_quote(url);
    if (token.empty()) return std::system(cmd.c_str());
    FILE * pipe = popen((cmd + " --config -").c_str(), "w");
    if (!pipe) return -1;
    const std::string config = "header = \"Authorization: Bearer " + token + "\"\n";
    const bool ok = std::fwrite(config.data(), 1, config.size(), pipe) == config.size();
    const int rc = pclose(pipe);
    return ok ? rc : -1;
#endif
}

struct hf_spec {
    std::string repo;
    std::string filename = "model.mercan";
};

static hf_spec parse_hf_spec(const std::string & input) {
    hf_spec out;
    const auto colon = input.find(':');
    out.repo = colon == std::string::npos ? input : input.substr(0, colon);
    if (colon != std::string::npos) out.filename = input.substr(colon + 1);

    const auto slash = out.repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= out.repo.size() ||
        out.repo.find('/', slash + 1) != std::string::npos) {
        die("Hugging Face model must be owner/repo or owner/repo:filename.mercan");
    }
    const std::string owner = out.repo.substr(0, slash), name = out.repo.substr(slash + 1);
    if (owner == "." || owner == ".." || name == "." || name == ".." ||
        !safe_hf_component(out.repo, true) || !safe_hf_component(out.filename, false)) {
        die("invalid characters in Hugging Face model reference");
    }
    if (out.filename.size() < 7 || out.filename.substr(out.filename.size() - 7) != ".mercan") {
        die("Hugging Face artifact must end in .mercan");
    }
    return out;
}

static fs::path pull_hf(const hf_spec & spec, bool force = false) {
    fs::path dst = fs::path(cache_root()) / "huggingface" / spec.repo / spec.filename;
    if (!force && fs::exists(dst) && fs::file_size(dst) > 0) {
        std::cout << "Using cached model: " << dst.u8string() << "\n";
        return dst;
    }

    fs::create_directories(dst.parent_path());
    fs::path tmp = dst;
    tmp += ".part";
    std::error_code ec;
    fs::remove(tmp, ec);

    const std::string url = "https://huggingface.co/" + spec.repo + "/resolve/main/" + spec.filename + "?download=true";
    std::cout << "Pulling " << spec.repo << "/" << spec.filename << " from Hugging Face...\n";

    const int rc = hf_download(url, tmp);
    if (rc != 0 || !fs::exists(tmp) || fs::file_size(tmp) == 0) {
        fs::remove(tmp, ec);
        die("download failed; check curl, repository access and 'hf auth login' or HF_TOKEN");
    }
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(dst, ec);
        ec.clear();
        fs::rename(tmp, dst, ec);
    }
    if (ec) die("could not move downloaded model into cache: " + ec.message());

    std::cout << "Saved: " << dst.u8string() << "\n";
    return dst;
}

static fs::path resolve_model(const std::string & input) {
    fs::path p=fs::u8path(input);
    if (fs::exists(p)) return fs::absolute(p);
    if (p.is_absolute() || p.extension()==".mercan") {
        // owner/repo:file.mercan is a remote reference, not a local path.
        if (input.find(':')==std::string::npos || p.is_absolute()) die("local model file not found: "+input);
    }
    return pull_hf(parse_hf_spec(input));
}

// ---- Web search (CLI-side, unconditional) ----
// This model has no tool-calling ability, so when --web-search is on, the CLI itself
// performs the search and fetches the top pages before the prompt ever reaches the model;
// the model just sees the results as plain text. Best-effort HTML scraping: no API key.

static std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

static std::string url_encode(const std::string & s) {
    static const char * hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out += static_cast<char>(c);
        } else {
            out += '%';
            out += hex[(c >> 4) & 0xF];
            out += hex[c & 0xF];
        }
    }
    return out;
}

// GET via curl, captured through a pipe. Bounded to avoid unbounded memory use on huge pages.
static std::string http_get(const std::string & url) {
#ifdef _WIN32
    return http_get_windows(url);
#else
    const std::string cmd = "curl -s -L --max-time 15 -A 'Mozilla/5.0' " + shell_quote(url) + " 2>/dev/null";
    std::string out;
    FILE * pipe = popen(cmd.c_str(), "r");
    if (!pipe) return out;
    char buf[4096];
    const size_t cap = 2 * 1024 * 1024; // 2 MiB safety cap per request
    size_t n;
    while (out.size() < cap && (n = fread(buf, 1, sizeof(buf), pipe)) > 0) {
        out.append(buf, n);
    }
    pclose(pipe);
    return out;
#endif
}

static void replace_all(std::string & s, const std::string & from, const std::string & to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

static std::string strip_html(const std::string & html) {
    std::string s = html;
    auto remove_block = [&](const std::string & tag) {
        const std::string open = "<" + tag;
        const std::string close = "</" + tag + ">";
        size_t pos = 0;
        while ((pos = s.find(open, pos)) != std::string::npos) {
            const size_t end_open = s.find('>', pos);
            if (end_open == std::string::npos) { s.erase(pos); break; }
            const size_t close_pos = s.find(close, end_open);
            if (close_pos == std::string::npos) { s.erase(pos); break; }
            s.erase(pos, close_pos + close.size() - pos);
        }
    };
    remove_block("script");
    remove_block("style");

    std::string out;
    out.reserve(s.size());
    bool in_tag = false;
    for (char c : s) {
        if (c == '<') { in_tag = true; continue; }
        if (c == '>') { in_tag = false; out += ' '; continue; }
        if (!in_tag) out += c;
    }

    replace_all(out, "&nbsp;", " ");
    replace_all(out, "&amp;", "&");
    replace_all(out, "&quot;", "\"");
    replace_all(out, "&#39;", "'");
    replace_all(out, "&#x27;", "'");
    replace_all(out, "&lt;", "<");
    replace_all(out, "&gt;", ">");

    std::string collapsed;
    collapsed.reserve(out.size());
    bool last_space = false;
    for (char c : out) {
        const bool is_space = std::isspace(static_cast<unsigned char>(c)) != 0;
        if (is_space) {
            if (!last_space) collapsed += ' ';
            last_space = true;
        } else {
            collapsed += c;
            last_space = false;
        }
    }
    const size_t b = collapsed.find_first_not_of(' ');
    if (b == std::string::npos) return {};
    const size_t e = collapsed.find_last_not_of(' ');
    return collapsed.substr(b, e - b + 1);
}

struct web_result {
    std::string title;
    std::string url;
    std::string snippet;
};

static void append_utf8(std::string & out, unsigned int cp) {
    if (cp <= 0x7F) {
        out += static_cast<char>(cp);
    } else if (cp <= 0x7FF) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp <= 0xFFFF) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

static int hex4(const std::string & s, size_t pos) {
    if (pos + 4 > s.size()) return -1;
    int v = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char c = s[pos + i];
        int d;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return -1;
        v = (v << 4) | d;
    }
    return v;
}

// Reads a JSON string value for "key": "..." out of a raw object slice (Python's json.dumps
// spacing), handling \uXXXX escapes (incl. surrogate pairs) and the usual backslash escapes.
// No general JSON parser needed for this flat shape.
static std::string json_extract_string(const std::string & obj, const std::string & key) {
    size_t pos = obj.find("\"" + key + "\"");
    if (pos == std::string::npos) return {};
    pos = obj.find(':', pos);
    if (pos == std::string::npos) return {};
    ++pos;
    while (pos < obj.size() && std::isspace(static_cast<unsigned char>(obj[pos]))) ++pos;
    if (pos >= obj.size() || obj[pos] != '"') return {};
    ++pos;

    std::string out;
    while (pos < obj.size() && obj[pos] != '"') {
        if (obj[pos] == '\\' && pos + 1 < obj.size()) {
            const char e = obj[pos + 1];
            if (e == 'u') {
                const int cp = hex4(obj, pos + 2);
                if (cp < 0) { pos += 2; continue; }
                pos += 6;
                if (cp >= 0xD800 && cp <= 0xDBFF && pos + 1 < obj.size() && obj[pos] == '\\' && obj[pos + 1] == 'u') {
                    const int low = hex4(obj, pos + 2);
                    if (low >= 0xDC00 && low <= 0xDFFF) {
                        const unsigned int combined = 0x10000 + ((static_cast<unsigned int>(cp) - 0xD800) << 10) + (static_cast<unsigned int>(low) - 0xDC00);
                        append_utf8(out, combined);
                        pos += 6;
                        continue;
                    }
                }
                append_utf8(out, static_cast<unsigned int>(cp));
                continue;
            }
            switch (e) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': break;
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                default: out += e; break;
            }
            pos += 2;
            continue;
        }
        out += obj[pos];
        ++pos;
    }
    return out;
}

// Finds the matching closing '}' for the object opening at s[start], respecting string
// literals so braces inside quoted text don't throw off the depth count.
static size_t json_object_end(const std::string & s, size_t start) {
    int depth = 0;
    bool in_string = false;
    for (size_t i = start; i < s.size(); ++i) {
        const char c = s[i];
        if (in_string) {
            if (c == '\\') { ++i; continue; }
            if (c == '"') in_string = false;
            continue;
        }
        if (c == '"') { in_string = true; continue; }
        if (c == '{') ++depth;
        else if (c == '}') { --depth; if (depth == 0) return i; }
    }
    return std::string::npos;
}

// Queries a self-hosted SearXNG instance's JSON API (open source, no API key). Public
// instances tend to sit behind bot-detection that blocks unauthenticated scripts, so this
// is meant to point at an instance the user runs themselves (e.g. via Docker, on their own
// network) rather than a public one.
static std::vector<web_result> web_search_query(const std::string & query, int max_results, const std::string & searxng_base) {
    std::vector<web_result> results;
    const std::string url = searxng_base + "/search?q=" + url_encode(query) + "&format=json";
    const std::string body = http_get(url);
    if (body.empty()) return results;

    const size_t results_key = body.find("\"results\"");
    if (results_key == std::string::npos) return results;
    const size_t bracket = body.find('[', results_key);
    if (bracket == std::string::npos) return results;

    size_t pos = bracket + 1;
    while (static_cast<int>(results.size()) < max_results) {
        const size_t obj_start = body.find('{', pos);
        if (obj_start == std::string::npos) break;
        const size_t obj_end = json_object_end(body, obj_start);
        if (obj_end == std::string::npos) break;
        const std::string obj = body.substr(obj_start, obj_end - obj_start + 1);

        const std::string title = json_extract_string(obj, "title");
        const std::string result_url = json_extract_string(obj, "url");
        const std::string content = json_extract_string(obj, "content");
        if (!title.empty() && !result_url.empty()) {
            results.push_back({title, result_url, content});
        }
        pos = obj_end + 1;
    }
    return results;
}

static std::string fetch_page_excerpt(const std::string & url, size_t max_chars) {
    const std::string html = http_get(url);
    if (html.empty()) return {};
    std::string text = strip_html(html);
    if (text.size() > max_chars) text.resize(max_chars);
    return text;
}

// Mandatory when --web-search is on: always searches and fetches, regardless of what the
// model would have "wanted" to do, since this model can't decide that for itself.
static std::string build_web_context(
    const std::string & query, int max_results, size_t max_chars_per_page, const std::string & searxng_base) {
    std::cerr << "[web-search] araniyor: \"" << query << "\" (" << searxng_base << ")\n";
    const auto results = web_search_query(query, max_results, searxng_base);
    if (results.empty()) {
        std::cerr << "[web-search] sonuc bulunamadi (SearXNG'e ulasilamadi mi? --web-search-url ile kontrol et), aramasiz devam ediliyor.\n";
        return {};
    }

    // Deliberately avoids bracket/tag-style markup (e.g. "[FOO]") around the sources: a small
    // model tends to mimic whatever formatting it just saw in its own input, and previous
    // wording here got echoed back verbatim as fake section labels in the model's answer.
    std::ostringstream oss;
    oss << "Web arama sonuclari:\n\n";
    int idx = 1;
    for (const auto & r : results) {
        std::cerr << "[web-search] okunuyor (" << idx << "/" << results.size() << "): " << r.url << "\n";
        std::string excerpt = fetch_page_excerpt(r.url, max_chars_per_page);
        if (excerpt.empty()) excerpt = r.snippet;
        oss << idx << ") " << r.title << " (" << r.url << ")\n" << excerpt << "\n\n";
        ++idx;
    }
    oss << "Yukaridaki kaynaklara dayanarak soruyu bir kere, net ve kisa sekilde cevapla. "
        << "Arama yapma surecini anlatma, sadece cevabi yaz. "
        << "Kaynaklarda bilgi yoksa bunu soyle, tahmin yurutme.";
    return oss.str();
}

static constexpr const char * DEFAULT_SYSTEM_PROMPT =
    "Türkçe, doğal ve kısa yanıt ver. Kullanıcı ayrıntı istemedikçe en fazla bir kısa "
    "cümle yaz; cevabı verdikten sonra dur. Yalnızca sorulanı yanıtla. Selamlaşmaya "
    "kısa bir selamla karşılık ver. Kendini tanıtma, takip sorusu sorma, liste, örnek "
    "veya yeni konu ekleme. Bilmediğin şeyi uydurma; tehlikeli isteklere kısa ve "
    "güvenli yanıt ver.";

struct run_options {
    std::string model;
    std::string prompt;
    std::string system = DEFAULT_SYSTEM_PROMPT;
    std::string role_system = "sistem";
    std::string role_user = "kullanici";
    std::string role_assistant = "asistan";
    int max_tokens = 256;
    float temperature = 0.0f;
    int top_k = 40;
    float top_p = 0.9f;
    float repeat_penalty = 1.05f;
    int repeat_last_n = 64;
    uint32_t seed = 0;
    bool use_seed = false;
    bool web_search = false;
    int web_results = 3;
    size_t web_chars_per_page = 1500;
    std::string web_search_url = "http://localhost:8080";
    int threads = 0;
    std::vector<std::string> plugins;
    int gpu_layers = 0;
    bool gpu_layers_set = false;
    std::string device = "auto";
    std::string preview_tokenizer;
    uint32_t program_context = 1024;
    bool program_context_set = false;
    bool unsupported_program_option = false;
};

using chat_messages = std::vector<std::pair<std::string, std::string>>;

struct cli_output { std::string text; bool stream; };
static int receive_generation(const char * bytes, size_t size, void * user) {
    auto & output = *static_cast<cli_output *>(user);
    output.text.append(bytes, size);
    if (output.stream) std::cout.write(bytes, static_cast<std::streamsize>(size)).flush();
    return 1;
}
static std::string generate(mercan_model * model, const run_options & opt,
                            const chat_messages & messages, bool stream_to_stdout = true,
                            mercan_session * session = nullptr) {
    auto cp = mercan_context_default_params();
    if (opt.threads > 0) cp.n_threads = cp.n_threads_batch = opt.threads;
    mercan_generation_params_v1 params{};
    mercan_generation_default_params_v1(&params, sizeof(params));
    params.max_tokens = opt.max_tokens;
    params.temperature = opt.temperature;
    params.top_k = opt.top_k;
    params.top_p = opt.top_p;
    params.repeat_penalty = opt.repeat_penalty;
    params.repeat_last_n = opt.repeat_last_n;
    params.use_seed = opt.use_seed;
    params.seed = opt.seed;
    std::vector<mercan_chat_message_v1> native_messages;
    for (const auto & message : messages)
        native_messages.push_back({message.first.c_str(), message.second.data(), message.second.size()});
    auto * request = session ? mercan_session_chat_begin_v1(session, native_messages.data(), native_messages.size(),
        opt.role_system.c_str(), opt.role_user.c_str(), opt.role_assistant.c_str(), &params) :
        mercan_chat_begin_v1(model, native_messages.data(), native_messages.size(),
        opt.role_system.c_str(), opt.role_user.c_str(), opt.role_assistant.c_str(), cp, &params);
    if (!request) die(std::string("generation initialization failed: ") + mercan_last_error());
    cli_output output{{}, stream_to_stdout};
    int rc = mercan_generation_run_v1(request, receive_generation, &output);
    if (session && rc == 0 && mercan_generation_commit_session_v1(request) != 0) rc = -1;
    const std::string error = rc < 0 ? mercan_last_error() : "";
    mercan_generation_free_v1(request);
    if (rc < 0) die("generation failed: " + error);
    return output.text;
}

// A structured model's next step is a whole provider-owned program.
// The standard single-token sampler/session remains unchanged.
static int run_program_model(const fs::path & path, const run_options & opt) {
    if (opt.device == "cuda" || (opt.gpu_layers_set && opt.gpu_layers != 0))
        die("structured Gulec vMTP currently supports CPU only; CUDA is not silently downgraded");
    if (opt.web_search || opt.unsupported_program_option || opt.threads != 0)
        die("structured preview supports raw prompts, temperature, top-k, seed, --context and -n only; no chat template, web search, thread tuning, top-p or repeat penalty");
    if (opt.max_tokens <= 0 || opt.max_tokens > 4096 || opt.top_k <= 0 ||
        !std::isfinite(opt.temperature) || opt.temperature < 0)
        die("invalid program generation settings");
    const auto model_path = path.u8string();
    const char * preview = opt.preview_tokenizer.empty() ? nullptr : opt.preview_tokenizer.c_str();
    uint64_t seed = opt.use_seed ? opt.seed : std::random_device{}();
    std::unique_ptr<mercan_program_session, decltype(&mercan_program_free)> session(
        mercan_program_open(model_path.c_str(), opt.program_context, seed, preview),
        mercan_program_free);
    if (!session) {
        std::string msg = mercan_program_last_error();
        if (opt.preview_tokenizer.empty() &&
            msg == "model-declared structured tokenizer is not installed" &&
            mercan_tokenizer_find_v1("gulec_v4_native017_preview"))
            msg += "; for the Gulec research preview, explicitly pass --gulec-preview (0.17 tokenizer, not exact 0.21)";
        die("structured model load failed: " + msg);
    }
    std::cerr << "Backend: cpu (structured programs)\n";
    if (preview) std::cerr << "WARNING: explicit preview tokenizer " << preview
                           << "; exact training-tokenizer parity is not guaranteed.\n";
    std::cerr << "Raw text continuation; -n limits generated program units, not BPE tokens.\n";
    auto generate_programs = [&](const std::string & prompt) -> bool {
        const uint64_t turn_seed = opt.use_seed ? opt.seed : std::random_device{}();
        const int n = mercan_program_prefill(session.get(), prompt.data(), prompt.size(), turn_seed);
        if (n < 0) { std::cerr << "Prefill failed: " << mercan_program_last_error() << "\n"; return false; }
        std::string pending;
        // Preserve complete valid UTF-8 across program boundaries. Invalid
        // lexical bytes are replaced explicitly rather than emitted as broken text.
        auto emit = [&](bool final) {
            size_t pos = 0;
            while (pos < pending.size()) {
                unsigned char lead = pending[pos];
                size_t len = lead < 0x80 ? 1 : lead >= 0xc2 && lead <= 0xdf ? 2 :
                    lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0;
                if (len && pending.size() - pos < len && !final) break;
                bool valid = len && pending.size() - pos >= len;
                uint32_t cp = len == 1 ? lead : len == 2 ? lead & 31 : len == 3 ? lead & 15 : lead & 7;
                if (valid) for (size_t j = 1; j < len; ++j) {
                    unsigned char byte = pending[pos+j];
                    if ((byte & 0xc0) != 0x80) { valid = false; break; }
                    cp = (cp << 6) | (byte & 63);
                }
                if (valid && ((len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
                    (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff)) valid = false;
                if (valid) { std::cout.write(pending.data()+pos, len); pos += len; }
                else { std::cout << "\xef\xbf\xbd"; ++pos; }
            }
            pending.erase(0, pos);
            std::cout.flush();
        };
        int generated = 0;
        for (; generated < opt.max_tokens; ++generated) {
            char buf[16384];
            const int count = mercan_program_next(session.get(), opt.temperature, uint32_t(opt.top_k), buf, sizeof buf);
            if (count < 0) {
                emit(true); std::cout << "\n";
                std::cerr << "Generation failed: " << mercan_program_last_error() << "\n"; return false;
            }
            if (!count) break;
            pending.append(buf, size_t(count)); emit(false);
        }
        emit(true); std::cout << "\n";
        std::cerr << "Prompt: " << n << " units; generated: " << generated << " units.\n";
        return true;
    };
    if (!opt.prompt.empty()) return generate_programs(opt.prompt) ? 0 : 1;
    std::cout << "Gulec structured continuation ready. Each line is an independent prompt. /exit to quit.\n";
    for (std::string line; std::cout << "> " << std::flush, std::getline(std::cin, line); ) {
        if (line == "/exit" || line == "/quit") break;
        if (!line.empty()) generate_programs(line);
    }
    return 0;
}

static void print_help() {
    std::cout
        << "Mercan CLI " << VERSION << "\n\n"
        << "Usage:\n"
        << "  mercan run <model.mercan|owner/repo[:file.mercan]> [options]\n"
        << "  mercan pull <owner/repo[:file.mercan]>\n"
        << "  mercan arch list\n"
        << "  mercan tokenizer list\n"
        << "  mercan graph abi\n"
        << "  mercan tensor abi\n"
        << "  mercan kv abi\n"
        << "  mercan plugin list\n"
        << "  mercan plugin load <library>\n"
        << "  mercan --version\n\n"
        << "Run options:\n"
        << "  -p, --prompt TEXT       single-shot prompt (otherwise interactive)\n"
        << "  -s, --system TEXT       system prompt prepended to the conversation\n"
        << "                          (defaults to Mercan's built-in system prompt; pass an empty string to disable it)\n"
        << "  --role-system NAME      chat role header for system turns (default: sistem)\n"
        << "  --role-user NAME        chat role header for user turns (default: kullanici)\n"
        << "  --role-assistant NAME   chat role header for assistant turns (default: asistan)\n"
        << "  -n, --max-tokens N      maximum generated tokens/program units (default 256)\n"
        << "  --gulec-preview         opt in to experimental native 0.17 Gulec tokenizer\n"
        << "  --preview-tokenizer NAME  explicit registered structured preview provider\n"
        << "  --context N            structured context positions (2..4096, default 1024)\n"
        << "  --temperature F         sampling temperature (default 0 = greedy)\n"
        << "  --seed N                reproducible sampling seed (0..4294967295)\n"
        << "  --top-k N               top-k sampling (default 40)\n"
        << "  --top-p F               nucleus cutoff (default 0.9)\n"
        << "  --repeat-penalty F      penalty applied to recent generated tokens (default 1.05; 1.0 = off)\n"
        << "  --repeat-last-n N       how many generated tokens the penalty looks at (default 64; 0 = off)\n"
        << "  --web-search            mandatory web search before every prompt (model has no tool-calling;\n"
        << "                          the CLI searches and fetches pages itself and hands the model the text).\n"
        << "                          Requires a SearXNG instance (open source, no API key); self-host it,\n"
        << "                          e.g. via Docker, and point --web-search-url at it.\n"
        << "  --web-search-url URL    SearXNG base URL (default http://localhost:8080)\n"
        << "  --web-results N         how many pages to fetch per search (default 3)\n"
        << "  --web-chars N           max characters read from each fetched page (default 1500)\n"
        << "  -t, --threads N         CPU threads\n"
        << "  --plugin PATH           load external architecture/tokenizer plugin\n"
        << "  --device auto|cpu|cuda  auto selects usable CUDA, otherwise CPU\n"
        << "  --gpu-layers N          GPU layers (-1 = all; 0 = CPU); explicit GPU requests must succeed\n"
        << "  mercan devices          show compiled backends and usable devices as JSON\n\n"
        << "Examples:\n"
        << "  mercan run model.mercan\n"
        << "  mercan run MercanAI/Mercan-0.8B-SFT\n"
        << "  mercan run MercanAI/Mercan-0.8B-SFT:model.mercan -p \"Merhaba\"\n"
        << "  mercan run model.mercan -s \"Sen yardımsever bir asistansın.\" -p \"Merhaba\"\n"
        << "  mercan run model.mercan --web-search -p \"Bugün hava durumu nasıl?\"\n";
}

static void load_plugin_or_die(const std::string & path) {
    const int rc = mercan_plugin_load_v1(path.c_str());
    if (rc < 0) die(std::string("plugin load failed: ") + mercan_plugin_last_error_v1());
}

static void load_plugins_from_env() {
    const char * raw = std::getenv("MERCAN_PLUGINS");
    if (!raw || !*raw) return;
    const char separator =
#ifdef _WIN32
        ';';
#else
        ':';
#endif
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, separator)) {
        if (!item.empty()) load_plugin_or_die(item);
    }
}

static int command_run(int argc, char ** argv) {
    if (argc < 3) die("missing model; try 'mercan run --help'");
    run_options opt;
    opt.model = argv[2];
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> std::string {
            if (++i >= argc) die(std::string("missing value for ") + flag);
            return argv[i];
        };
        if (a == "-p" || a == "--prompt") opt.prompt = need(a.c_str());
        else if (a == "-s" || a == "--system") { opt.system = need(a.c_str()); opt.unsupported_program_option = !opt.system.empty() || opt.unsupported_program_option; }
        else if (a == "--gulec-preview") opt.preview_tokenizer = "gulec_v4_native017_preview";
        else if (a == "--preview-tokenizer") opt.preview_tokenizer = need(a.c_str());
        else if (a == "--context") { const auto value = std::stoi(need(a.c_str())); if (value < 2 || value > 4096) die("context must be 2..4096"); opt.program_context = uint32_t(value); opt.program_context_set = true; }
        else if (a == "--role-system") { opt.role_system = need(a.c_str()); opt.unsupported_program_option = true; }
        else if (a == "--role-user") { opt.role_user = need(a.c_str()); opt.unsupported_program_option = true; }
        else if (a == "--role-assistant") { opt.role_assistant = need(a.c_str()); opt.unsupported_program_option = true; }
        else if (a == "-n" || a == "--max-tokens") opt.max_tokens = std::stoi(need(a.c_str()));
        else if (a == "--temperature") opt.temperature = std::stof(need(a.c_str()));
        else if (a == "--top-k") opt.top_k = std::stoi(need(a.c_str()));
        else if (a == "--top-p") { opt.top_p = std::stof(need(a.c_str())); opt.unsupported_program_option = true; }
        else if (a == "--repeat-penalty") { opt.repeat_penalty = std::stof(need(a.c_str())); opt.unsupported_program_option = true; }
        else if (a == "--repeat-last-n") { opt.repeat_last_n = std::stoi(need(a.c_str())); opt.unsupported_program_option = true; }
        else if (a == "--seed") {
            const auto value = need(a.c_str());
            size_t end = 0;
            const auto seed = std::stoull(value, &end);
            if (value.empty() || value[0] == '-' || end != value.size() || seed > UINT32_MAX) die("seed must be in 0..4294967295");
            opt.seed = static_cast<uint32_t>(seed); opt.use_seed = true;
        }
        else if (a == "--web-search") opt.web_search = true;
        else if (a == "--web-search-url") opt.web_search_url = need(a.c_str());
        else if (a == "--web-results") opt.web_results = std::stoi(need(a.c_str()));
        else if (a == "--web-chars") opt.web_chars_per_page = static_cast<size_t>(std::stoul(need(a.c_str())));
        else if (a == "-t" || a == "--threads") opt.threads = std::stoi(need(a.c_str()));
        else if (a == "--plugin") opt.plugins.push_back(need(a.c_str()));
        else if (a == "--device") opt.device = need(a.c_str());
        else if (a == "--gpu-layers") { opt.gpu_layers = std::stoi(need(a.c_str())); opt.gpu_layers_set = true; }
        else if (a == "-h" || a == "--help") { print_help(); return 0; }
        else die("unknown option: " + a);
    }

    for (const auto & plugin : opt.plugins) load_plugin_or_die(plugin);
    mercan_backend_init();
    mercan_model_params mp = mercan_model_default_params();
    if (opt.device != "auto" && opt.device != "cpu" && opt.device != "cuda") die("device must be auto, cpu, or cuda");
    if (opt.gpu_layers < -1) die("gpu-layers must be >= -1");
    if (opt.device == "cpu" && opt.gpu_layers_set && opt.gpu_layers != 0) die("device=cpu conflicts with GPU layers");
    if (opt.device == "cuda" && opt.gpu_layers_set && opt.gpu_layers == 0) die("device=cuda conflicts with gpu-layers=0");
    // Resolve the architecture before automatic CUDA placement. Explicit
    // device requests still retain their existing validation semantics.
    if (opt.device == "cuda" && !mercan_cuda_available_v1())
        die("CUDA requested but unavailable in this runtime. Check 'mercan devices', the CUDA build and NVIDIA driver.");
    fs::path model_path = resolve_model(opt.model);
    std::cout << "Loading " << model_path.u8string() << "...\n";
    const int program = mercan_program_probe(model_path.u8string().c_str());
    if (program < 0) die(std::string("model metadata: ") + mercan_program_last_error());
    if (program == 1) {
        const int rc = run_program_model(model_path, opt);
        mercan_backend_free();
        return rc;
    }
    if (!opt.preview_tokenizer.empty() || opt.program_context_set)
        die("structured tokenizer/context options require a structured model");
    if (opt.device == "auto") {
        if (opt.gpu_layers_set) opt.device = opt.gpu_layers == 0 ? "cpu" : "cuda";
        else opt.device = mercan_cuda_available_v1() ? "cuda" : "cpu";
    }
    if (!opt.gpu_layers_set) opt.gpu_layers = opt.device == "cuda" ? -1 : 0;
    // Validate explicit CUDA before resolving/downloading a remote model.
    if (opt.device == "cuda" && !mercan_cuda_available_v1())
        die("CUDA requested but unavailable in this runtime. Check 'mercan devices', the CUDA build and NVIDIA driver.");
    mp.n_gpu_layers = opt.gpu_layers;
    mercan_model * model = mercan_model_load_device_v1(model_path.u8string().c_str(), mp, opt.device.c_str());
    if (!model) die(std::string("model load failed: ") + mercan_last_error());
    std::cout << "Backend: " << mercan_model_device_v1(model) << "\n";

    auto cp = mercan_context_default_params();
    if (opt.threads > 0) cp.n_threads = cp.n_threads_batch = opt.threads;
    auto * session = mercan_session_create_v1(model, cp);
    if (!session) die(std::string("session creation failed: ") + mercan_last_error());
    chat_messages transcript;
    if (!opt.system.empty()) transcript.emplace_back("system", opt.system);

    if (!opt.prompt.empty()) {
        std::string user_content = opt.prompt;
        if (opt.web_search) {
            const std::string context = build_web_context(opt.prompt, opt.web_results, opt.web_chars_per_page, opt.web_search_url);
            if (!context.empty()) user_content = context + "\n\nKullanicinin sorusu: " + opt.prompt;
        }
        transcript.emplace_back("user", user_content);
        generate(model, opt, transcript, true, session);
        std::cout << "\n";
    } else {
        std::cout << "Mercan ready. Type /exit to quit.\n\n";
        std::string line;
        while (true) {
            std::cout << "> " << std::flush;
            if (!std::getline(std::cin, line)) break;
            if (line == "/exit" || line == "/quit") break;
            if (line.empty()) continue;
            std::string user_content = line;
            if (opt.web_search) {
                const std::string context = build_web_context(line, opt.web_results, opt.web_chars_per_page, opt.web_search_url);
                if (!context.empty()) user_content = context + "\n\nKullanicinin sorusu: " + line;
            }
            transcript.emplace_back("user", user_content);
            const std::string answer = generate(model, opt, transcript, true, session);
            std::cout << "\n\n";
            transcript.emplace_back("assistant", answer);
        }
    }

    mercan_session_free_v1(session);
    mercan_model_free(model);
    mercan_backend_free();
    return 0;
}

static int command_arch(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "list") {
        die("usage: mercan arch list");
    }
    const size_t count = mercan_arch_count_v1();
    std::cout << "Mercan Architecture SDK ABI " << MERCAN_ARCH_ABI_VERSION << "\n";
    for (size_t i = 0; i < count; ++i) {
        const mercan_architecture_v1 * arch = mercan_arch_at_v1(i);
        if (!arch) continue;
        std::cout << arch->name;
        if (arch->display_name && *arch->display_name) std::cout << "\t" << arch->display_name;
        if (arch->default_tokenizer && *arch->default_tokenizer) std::cout << "\ttokenizer=" << arch->default_tokenizer;
        if (arch->flags & MERCAN_ARCH_GRAPH_ABI_V1_PRIMITIVES) std::cout << "\tgraph-abi-v1";
        if (arch->flags & MERCAN_ARCH_TENSOR_ABI_V1) std::cout << "\ttensor-abi-v1";
        if (arch->flags & MERCAN_ARCH_KV_ABI_V1) std::cout << "\tkv-abi-v1";
        if (arch->flags & MERCAN_ARCH_GRAPH_CALLBACK_V1) std::cout << "\tgraph-callback-v1";
        if (arch->flags & MERCAN_ARCH_PROGRAM_V1) std::cout << "\tprogram-v1";
        if (arch->flags & MERCAN_ARCH_BUILTIN) std::cout << "\tbuiltin";
        std::cout << "\n";
    }
    return 0;
}

static int command_graph(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "abi") {
        die("usage: mercan graph abi");
    }
    std::cout << "Mercan Graph ABI " << MERCAN_GRAPH_ABI_VERSION << "\n"
              << "tensor_handles=opaque\n"
              << "primitives=get_rows,cast_f32,swiglu_split,view_2d,mul,add,concat,matmul,rms_norm,rope_ext,self_attention\n"
              << "attention=runtime-owned-mask-and-cache\n"
              << "outputs=set_output,finalize\n"
              << "tensor_resolver=tensor-abi-v1\n";
    return 0;
}


static int command_plugin(int argc, char ** argv) {
    if (argc < 3) die("usage: mercan plugin <list|load PATH>");
    const std::string action = argv[2];
    if (action == "load") {
        if (argc != 4) die("usage: mercan plugin load <library>");
        load_plugin_or_die(argv[3]);
    } else if (action != "list") {
        die("usage: mercan plugin <list|load PATH>");
    }
    std::cout << "Mercan Plugin ABI " << MERCAN_PLUGIN_ABI_VERSION << "\n";
    for (size_t i = 0; i < mercan_plugin_count_v1(); ++i) {
        const char * name = mercan_plugin_name_v1(i);
        const char * version = mercan_plugin_version_v1(i);
        const char * path = mercan_plugin_path_v1(i);
        std::cout << (name ? name : "<unnamed>");
        if (version && *version) std::cout << "\tversion=" << version;
        if (path && *path) std::cout << "\t" << path;
        std::cout << "\n";
    }
    return 0;
}

static int command_kv(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "abi") {
        die("usage: mercan kv abi");
    }
    std::cout << "Mercan KV Cache ABI " << MERCAN_KV_ABI_VERSION << "\n"
              << "handles=opaque\n"
              << "views=base,sliding-window\n"
              << "batch_tensors=k_indices,v_indices,attention_mask\n"
              << "mutation=runtime-owned\n";
    return 0;
}

static int command_tensor(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "abi") {
        die("usage: mercan tensor abi");
    }
    std::cout << "Mercan Tensor ABI " << MERCAN_TENSOR_ABI_VERSION << "\n"
              << "handles=opaque\n"
              << "lookup=tensor_by_name,require_tensor\n"
              << "declarations=required,optional,weight,state\n";
    return 0;
}

static int command_tokenizer(int argc, char ** argv) {
    if (argc != 3 || std::string(argv[2]) != "list") {
        die("usage: mercan tokenizer list");
    }
    const size_t count = mercan_tokenizer_count_v1();
    std::cout << "Mercan Tokenizer SDK ABI " << MERCAN_TOKENIZER_ABI_VERSION << "\n";
    for (size_t i = 0; i < count; ++i) {
        const mercan_tokenizer_v1 * tok = mercan_tokenizer_at_v1(i);
        if (!tok) continue;
        std::cout << tok->name;
        if (tok->display_name && *tok->display_name) std::cout << "\t" << tok->display_name;
        if (tok->flags & MERCAN_TOKENIZER_BACKEND_MANAGED) std::cout << "\tbackend-managed";
        if (tok->flags & MERCAN_TOKENIZER_PROGRAM_V1) std::cout << "\tprogram-v1";
        if (tok->flags & MERCAN_TOKENIZER_PREVIEW) std::cout << "\tpreview";
        if (tok->flags & MERCAN_TOKENIZER_BUILTIN) std::cout << "\tbuiltin";
        std::cout << "\n";
    }
    return 0;
}

static int mercan_main(int argc, char ** argv) {
    if (argc < 2) { print_help(); return 0; }
    const std::string cmd = argv[1];
    load_plugins_from_env(); // MERCAN_PLUGINS
    if (cmd == "--version" || cmd == "version") {
        std::cout << "mercan " << VERSION << " (libmercan " << mercan_version()
#ifdef MERCAN_CUDA_BUILD
                  << ", backend cuda)\n";
#else
                  << ", backend cpu)\n";
#endif
        return 0;
    }
    if (cmd == "-h" || cmd == "--help" || cmd == "help") { print_help(); return 0; }
    if (cmd == "arch") return command_arch(argc, argv);
    if (cmd == "tokenizer") return command_tokenizer(argc, argv);
    if (cmd == "graph") return command_graph(argc, argv);
    if (cmd == "tensor") return command_tensor(argc, argv);
    if (cmd == "kv") return command_kv(argc, argv);
    if (cmd == "plugin") return command_plugin(argc, argv);
    if (cmd == "devices") {
        mercan_backend_init();
        const char * snapshot = mercan_runtime_devices_json_v1();
        if (!snapshot) die(mercan_last_error());
        std::cout << snapshot << "\n";
        mercan_backend_free();
        return 0;
    }
    if (cmd == "pull") {
        if (argc < 3) die("missing Hugging Face repository");
        const auto p = pull_hf(parse_hf_spec(argv[2]), argc > 3 && std::string(argv[3]) == "--force");
        std::cout << p.u8string() << "\n";
        return 0;
    }
    if (cmd == "run") return command_run(argc, argv);
    die("unknown command: " + cmd);
    return 1;
}

#ifdef _WIN32
int wmain(int argc,wchar_t** argv){
    SetConsoleOutputCP(CP_UTF8);SetConsoleCP(CP_UTF8);
    std::vector<std::string> args;args.reserve(argc);
    for(int i=0;i<argc;++i)args.push_back(utf8(argv[i]));
    std::vector<char*> pointers;pointers.reserve(args.size()+1);
    for(auto& arg:args)pointers.push_back(arg.data());
    pointers.push_back(nullptr);
    return mercan_main(argc,pointers.data());
}
#else
int main(int argc,char** argv){return mercan_main(argc,argv);}
#endif
