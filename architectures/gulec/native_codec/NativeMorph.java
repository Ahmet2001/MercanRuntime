import java.nio.charset.StandardCharsets;
import java.util.*;
import zemberek.morphology.TurkishMorphology;
import zemberek.morphology.generator.WordGenerator;
import zemberek.morphology.analysis.SingleAnalysis;
import zemberek.morphology.analysis.WordAnalysis;

/** Exact Zemberek 0.21 semantics, embedded JVM: no separate process / stdin / socket. */
public final class NativeMorph {
 static final TurkishMorphology morph=TurkishMorphology.createWithDefaults();
 static final WordGenerator gen=morph.getWordGenerator();
 static final HexFormat hex=HexFormat.of();
 static String dec(String s){return new String(hex.parseHex(s),StandardCharsets.UTF_8);}
 static String enc(String s){return hex.formatHex(s.getBytes(StandardCharsets.UTF_8));}
 public static String realize(String req){
  String[] f=req.split("\t",-1);String stem=dec(f[0]);
  List<String> tags=Arrays.asList(f).subList(1,f.length);
  TreeSet<String> surfaces=new TreeSet<>();
  if(!stem.isEmpty()&&!tags.isEmpty()&&tags.size()<=64){
   for(WordGenerator.Result r:gen.generate(stem,tags)){
    var a=r.analysis;if(!a.isRegularWord()||!a.getStem().equals(stem))continue;
    List<String> chain=new ArrayList<>();var data=a.getMorphemeDataList();
    for(int i=1;i<data.size();i++)chain.add(data.get(i).morpheme.id);
    if(chain.equals(tags))surfaces.add(r.surface);
   }
  }
  return surfaces.size()==1?"OK "+enc(surfaces.first()):"INVALID";
 }
 public static String analyze(String req){
  String[] fields=req.split("\t",-1);List<String> words=new ArrayList<>();List<WordAnalysis> candidates=new ArrayList<>();
  for(String f:fields){String w=dec(f);words.add(w);WordAnalysis a=morph.analyze(w);candidates.add(new WordAnalysis(w,a.getNormalizedInput(),a.getAnalysisResults()));}
  List<SingleAnalysis> selected=morph.disambiguate(String.join(" ",words),candidates).bestAnalysis();
  if(selected.size()!=words.size())throw new IllegalStateException("analysis count");
  StringBuilder out=new StringBuilder();
  for(SingleAnalysis a:selected){
   if(a.isUnknown()||a.isRuntime())out.append("-\n");
   else {out.append(enc(a.getStem()));var data=a.getMorphemeDataList();for(int i=1;i<data.size();i++)out.append('\t').append(data.get(i).morpheme.id);out.append('\n');}
  }return out.toString();
 }
}
