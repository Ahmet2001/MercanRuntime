import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import zemberek.morphology.TurkishMorphology;
import zemberek.morphology.generator.WordGenerator;

/** Stateless function of stem and full post-root morpheme chain. */
public final class MixedWordRealizer {
    static final Base64.Encoder ENC=Base64.getEncoder();
    static final Base64.Decoder DEC=Base64.getDecoder();
    static String dec(String s){return new String(DEC.decode(s),StandardCharsets.UTF_8);}
    static String enc(String s){return ENC.encodeToString(s.getBytes(StandardCharsets.UTF_8));}
    public static void main(String[] args)throws Exception{
        TurkishMorphology morphology=TurkishMorphology.createWithDefaults();
        WordGenerator gen=morphology.getWordGenerator();
        BufferedReader in=new BufferedReader(new InputStreamReader(System.in,StandardCharsets.UTF_8));
        PrintWriter out=new PrintWriter(new OutputStreamWriter(System.out,StandardCharsets.UTF_8),true);
        String line;
        while((line=in.readLine())!=null){
            String[] f=line.split("\t",-1);
            if(f.length<4 || !f[0].equals("R"))throw new IllegalArgumentException("invalid request");
            int id=Integer.parseInt(f[1]);
            String stem=dec(f[2]);
            List<String> tags=Arrays.asList(f).subList(3,f.length);
            TreeSet<String> surfaces=new TreeSet<>();
            if(!stem.isEmpty() && tags.size()<=64){
                for(WordGenerator.Result r:gen.generate(stem,tags)){
                    var a=r.analysis;
                    if(!a.isRegularWord() || !a.getStem().equals(stem))continue;
                    List<String> chain=new ArrayList<>();
                    var data=a.getMorphemeDataList();
                    for(int i=1;i<data.size();i++)chain.add(data.get(i).morpheme.id);
                    if(!chain.equals(tags))continue;
                    surfaces.add(r.surface);
                }
            }
            // No arbitrary first candidate or dependence on original input.
            out.println("R2\t"+id+"\t"+surfaces.size()+"\t"+(surfaces.size()==1?enc(surfaces.first()):""));
        }
    }
}
