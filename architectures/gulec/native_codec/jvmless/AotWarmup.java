import java.util.HexFormat;
import java.nio.charset.StandardCharsets;
public final class AotWarmup {
 static String hex(String s){return HexFormat.of().formatHex(s.getBytes(StandardCharsets.UTF_8));}
 public static void main(String[] args){
  String[][] seq={{"bir","gün","küçük","çocuk","evlerinden","ayrıldı","."},{"İstanbul'da","42","öğrencilerimiz","yazıyorlar","!"},{"çalışmalarımızı","değerlendirecekler","?"},{"a","test_123","🙂","中文","."}};
  for(String[] words:seq){StringBuilder req=new StringBuilder();for(String w:words){if(req.length()>0)req.append('\t');req.append(hex(w));}System.out.print(NativeMorph.analyze(req.toString()));}
  for(String r:new String[]{"ev\tA3pl\tPnon\tLoc","kitab\tA3sg\tPnon\tAcc","gör\tPos\tPast\tA1sg","gül\tA3pl\tPnon\tNom"}){int i=r.indexOf('\t');System.out.println(NativeMorph.realize(hex(r.substring(0,i))+r.substring(i)));}
 }
}
