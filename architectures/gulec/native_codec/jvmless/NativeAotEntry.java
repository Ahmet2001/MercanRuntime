import java.nio.charset.StandardCharsets;
import org.graalvm.nativeimage.IsolateThread;
import org.graalvm.nativeimage.UnmanagedMemory;
import org.graalvm.nativeimage.c.function.CEntryPoint;
import org.graalvm.nativeimage.c.type.CCharPointer;
import org.graalvm.nativeimage.c.type.CTypeConversion;
import org.graalvm.word.WordFactory;

/** Native-image C entries delegate to the unchanged 0.21.0 implementation. */
public final class NativeAotEntry {
 static CCharPointer result(String s) {
  byte[] b=s.getBytes(StandardCharsets.UTF_8);
  CCharPointer p=UnmanagedMemory.malloc(WordFactory.unsigned((long)b.length+1));
  if (p.isNull()) return WordFactory.nullPointer();
  for(int i=0;i<b.length;i++) p.write(i,b[i]);
  p.write(b.length,(byte)0);
  return p;
 }
 @CEntryPoint(name="gulec_aot_analyze")
 public static CCharPointer analyze(IsolateThread t,CCharPointer input){
  try{return result(NativeMorph.analyze(CTypeConversion.toJavaString(input)));}
  catch(Throwable e){e.printStackTrace();return WordFactory.nullPointer();}
 }
 @CEntryPoint(name="gulec_aot_realize")
 public static CCharPointer realize(IsolateThread t,CCharPointer input){
  try{return result(NativeMorph.realize(CTypeConversion.toJavaString(input)));}
  catch(Throwable e){e.printStackTrace();return WordFactory.nullPointer();}
 }
 @CEntryPoint(name="gulec_aot_free")
 public static void free(IsolateThread t,CCharPointer p){if(p.isNonNull())UnmanagedMemory.free(p);}
}
