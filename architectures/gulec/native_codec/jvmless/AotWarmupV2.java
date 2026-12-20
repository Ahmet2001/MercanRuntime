import java.util.HexFormat;
import java.nio.charset.StandardCharsets;
public final class AotWarmupV2 {
 static String hex(String s){return HexFormat.of().formatHex(s.getBytes(StandardCharsets.UTF_8));}
 public static void main(String[] args){
  String[][] seq={{"bir","gün","küçük","çocuk","evlerinden","ayrıldı","."},{"İstanbul'da","42","öğrencilerimiz","yazıyorlar","!"},{"çalışmalarımızı","değerlendirecekler","?"},{"a","test_123","🙂","中文","."},{"kitaplarımızdaki","görebileceklerimiz","kütüphanedeki","evlerimizden","gitti","."}};
  int realized=0;
  for(String[] words:seq){StringBuilder req=new StringBuilder();for(String w:words){if(req.length()>0)req.append('\t');req.append(hex(w));}
   String result=NativeMorph.analyze(req.toString());System.out.print(result);
   for(String line:result.split("\n"))if(line.indexOf('\t')>=0){String r=NativeMorph.realize(line);System.out.println(r);if(r.startsWith("OK "))realized++;}
  }
  if(realized<3)throw new IllegalStateException("insufficient generation coverage "+realized);
  System.out.println("AOT_WARMUP_READY "+realized);
 }
}
