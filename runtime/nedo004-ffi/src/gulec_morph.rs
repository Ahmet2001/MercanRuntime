// Experimental native morphology bridge against Nedo's pinned 0.17.2 graph.
// All failures return null; unrecognized tag chains return INVALID.
use nedo_morph_bundle::{NativeMorphology,NativeDisambiguator};
use std::{collections::BTreeSet,ffi::{CString,c_char},panic::{catch_unwind,AssertUnwindSafe},ptr,slice};
struct State { morph:NativeMorphology<'static>, disamb:NativeDisambiguator }
const MORPH:&[u8]=include_bytes!("../../NedoTokenizer/assets/native/nedo-morph-v1.bin");
const MODEL:&[u8]=include_bytes!("../../NedoTokenizer/assets/native/model-compressed");
fn guard<T>(failure:T,f:impl FnOnce()->Option<T>)->T {catch_unwind(AssertUnwindSafe(f)).ok().flatten().unwrap_or(failure)}
fn hex(s:&str)->String {let mut o=String::with_capacity(s.len()*2);const H:&[u8]=b"0123456789abcdef";for b in s.bytes(){o.push(H[(b>>4)as usize]as char);o.push(H[(b&15)as usize]as char);}o}
fn unhex(s:&str)->Option<String>{if s.len()%2!=0{return None;}let b=s.as_bytes();let mut o=Vec::new();for pair in b.chunks_exact(2){let hi=(pair[0]as char).to_digit(16)?;let lo=(pair[1]as char).to_digit(16)?;o.push((hi*16+lo)as u8);}String::from_utf8(o).ok()}
fn realize(s:&State,req:&str)->Option<String>{
 let mut f=req.split('\t');let stem=unhex(f.next()?)?;let tags:Vec<_>=f.collect();
 if stem.is_empty()||tags.is_empty()||tags.len()>64{return Some("INVALID".into());}
 let results=s.morph.gulec_generate_exact_stem(&stem,&tags).ok()?;
 let mut surfaces=BTreeSet::new();for a in results{if s.morph.gulec_regular(&a).ok()?{surfaces.insert(a.surface_form);}}
 if surfaces.len()==1{Some(format!("OK {}",hex(surfaces.first()?)))}else{Some("INVALID".into())}
}
fn analyze(s:&State,req:&str)->Option<String>{
 let words:Vec<String>=req.split('\t').map(unhex).collect::<Option<_>>()?;
 let refs:Vec<&str>=words.iter().map(String::as_str).collect();
 let best=s.disamb.analyze_and_disambiguate(&s.morph,&refs).ok()?.best;
 if best.len()!=words.len(){return None;}
 let mut out=String::new();
 for a in best{
  if !s.morph.gulec_regular(&a).ok()? {out.push_str("-\n");continue;}
  out.push_str(&hex(&a.stem));for m in a.morphemes.iter().skip(1){out.push('\t');out.push_str(&m.id);}out.push('\n');
 }
 Some(out)
}
#[no_mangle] pub extern "C" fn gulec_morph_new()->*mut State{guard(ptr::null_mut(),||Some(Box::into_raw(Box::new(State{morph:NativeMorphology::parse(MORPH).ok()?,disamb:NativeDisambiguator::from_bytes(MODEL).ok()?}))))}
#[no_mangle] pub unsafe extern "C" fn gulec_morph_drop(p:*mut State){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle] pub unsafe extern "C" fn gulec_morph_free(p:*mut c_char){if !p.is_null(){drop(CString::from_raw(p));}}
unsafe fn run(p:*mut State,d:*const u8,n:usize,f:fn(&State,&str)->Option<String>)->*mut c_char{guard(ptr::null_mut(),||{let s=p.as_ref()?;let req=std::str::from_utf8(slice::from_raw_parts(d,n)).ok()?;Some(CString::new(f(s,req)?).ok()?.into_raw())})}
#[no_mangle] pub unsafe extern "C" fn gulec_morph_realize(p:*mut State,d:*const u8,n:usize)->*mut c_char{run(p,d,n,realize)}
#[no_mangle] pub unsafe extern "C" fn gulec_morph_analyze(p:*mut State,d:*const u8,n:usize)->*mut c_char{run(p,d,n,analyze)}
