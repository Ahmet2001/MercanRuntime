use std::{ffi::{CString,c_char},ptr,slice,panic::{catch_unwind,AssertUnwindSafe}};
use nedo_tokenizer::{Tokenizer,TokenizerConfig,SurfaceVocabulary,SurfaceRuntimeCache,SurfaceEncoderOptions};
struct State { tok:Tokenizer<'static>, vocab:SurfaceVocabulary, rt:SurfaceRuntimeCache }
fn guarded<T>(fallback:T,f:impl FnOnce()->Option<T>)->T {catch_unwind(AssertUnwindSafe(f)).ok().flatten().unwrap_or(fallback)}
#[no_mangle] pub unsafe extern "C" fn gulec_nedo_new(data:*const u8,n:usize)->*mut State {
 guarded(ptr::null_mut(),|| {
 if data.is_null() || n==0 {return None;}
 let bytes=slice::from_raw_parts(data,n);
 let vocab=SurfaceVocabulary::from_bytes(bytes).ok()?;
 let tok=Tokenizer::embedded(TokenizerConfig{contextual_disambiguation:false,..TokenizerConfig::default()}).ok()?;
 let rt=tok.surface_runtime_cache(1,SurfaceEncoderOptions::one_pass(true)).ok()?;
 Some(Box::into_raw(Box::new(State{tok,vocab,rt})))
 })
}
#[no_mangle] pub unsafe extern "C" fn gulec_nedo_drop(p:*mut State){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle] pub unsafe extern "C" fn gulec_nedo_string_free(p:*mut c_char){if !p.is_null(){drop(CString::from_raw(p));}}
#[no_mangle] pub unsafe extern "C" fn gulec_nedo_encode(p:*mut State,data:*const u8,n:usize)->*mut c_char {
 guarded(ptr::null_mut(),||{
 let s=p.as_mut()?;let inputs=[slice::from_raw_parts(data,n).to_vec()];
 let batch=s.tok.encode_surface_batch_with_runtime(&inputs,&[false],&s.vocab,&mut s.rt).ok()?;
 if batch.ids.len()<2 || batch.ids.len()!=batch.lengths.len() || batch.lengths.first()!=Some(&0)||batch.lengths.last()!=Some(&0){return None;}
 let value=batch.ids[1..batch.ids.len()-1].iter().map(|i|i.to_string()).collect::<Vec<_>>().join(" ");
 Some(CString::new(value).ok()?.into_raw())
 })
}
#[no_mangle] pub unsafe extern "C" fn gulec_nedo_scan(p:*mut State,data:*const u8,n:usize)->*mut c_char {
 guarded(ptr::null_mut(),||{
 let s=p.as_mut()?;let d=s.tok.tokenize(slice::from_raw_parts(data,n).to_vec()).ok()?;
 let text=d.units().iter().map(|u|format!("{}\t{}\t{:?}\t{:?}\n",u.span.start,u.span.end,u.kind,u.mode)).collect::<String>();
 Some(CString::new(text).ok()?.into_raw())
 })
}

#[no_mangle] pub unsafe extern "C" fn gulec_sha256_equal(data:*const u8,n:usize,hex:*const c_char)->i32{
 guarded(0,||{
  if data.is_null()||hex.is_null(){return None;}
  use sha2::{Digest,Sha256};
  let target=std::ffi::CStr::from_ptr(hex).to_str().ok()?;
  Some(i32::from(format!("{:x}",Sha256::digest(slice::from_raw_parts(data,n)))==target))
 })
}
