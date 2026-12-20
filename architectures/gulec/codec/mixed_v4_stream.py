"""V4 stream: bare lexical singleton or START roots [morphs] END.
No hidden surface bytes. Controls are framing, not recurrent inputs.
"""
LEX=32000;M=337;START=LEX+M;END=START+1

def flatten(units):
    out=[]
    for r,m in units:
        if not r or any(type(i)!=int or not 3<=i<LEX for i in r):raise ValueError("bad root")
        if any(type(i)!=int or not 0<=i<M for i in m):raise ValueError("bad morph")
        if len(r)==1 and not m:out.extend(r)
        else:out.extend((START,*r,*(LEX+i for i in m),END))
    return tuple(out)

def parse(stream):
    out=[];i=0
    while i<len(stream):
        t=stream[i];i+=1
        if type(t)!=int:raise ValueError("invalid ID")
        if 3<=t<LEX:out.append(((t,),()));continue
        if t!=START:raise ValueError("bad global ID")
        r=[];m=[]
        while i<len(stream) and type(stream[i])==int and 3<=stream[i]<LEX:r.append(stream[i]);i+=1
        while i<len(stream) and type(stream[i])==int and LEX<=stream[i]<START:m.append(stream[i]-LEX);i+=1
        if not r or (len(r)==1 and not m) or i>=len(stream) or stream[i]!=END:raise ValueError("bad framed unit")
        i+=1;out.append((tuple(r),tuple(m)))
    return out
