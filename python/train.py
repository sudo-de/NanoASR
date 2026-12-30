"""Single-utterance CPU training. Uses the deployment feature extractor."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import argparse,json,subprocess,wave
from pathlib import Path
import numpy as np
D,L,V=512,19,29
alphabet="_ abcdefghijklmnopqrstuvwxyz'"
exe=os.getenv("NANOASR_BIN",str(Path(__file__).resolve().parents[1]/"target"/"release"/"nanoasr"))

def init(seed=7):
    rng=np.random.default_rng(seed)
    return [(rng.standard_normal((m,n),dtype=np.float32)/np.float32(n**.5),np.zeros(m,'f'))
            for n,m in [(160,D)]+[(D,D)]*L+[(D,V)]]

def export(net,path,int4=False):
    """INT8 weights, or INT4 in the residual layers (NANO0002, low nibble first)."""
    with open(path,'wb') as out:
        out.write(b'NANO0002' if int4 else b'NANO0001')
        for i,(w,b) in enumerate(net):
            if not (np.isfinite(w).all() and np.isfinite(b).all()):
                raise ValueError("Unstable training")
            top=7 if int4 and 0<i<=L else 127
            scale=np.maximum(abs(w).max(1),1e-8)/top
            out.write(scale.astype('<f4').tobytes())
            out.write(b.astype('<f4').tobytes())
            q=np.rint(w/scale[:,None]).clip(-top,top).astype('i1')
            if top==7:q=(q[:,::2]&15)|((q[:,1::2]&15)<<4)
            out.write(q.tobytes())

def features(pcm):
    data=subprocess.check_output([exe,'--features'],input=pcm,stderr=subprocess.DEVNULL)
    return np.frombuffer(data,'<f4').reshape(-1,160)

def forward(net,f):
    w,b=net[0]
    x=f@w.T+b
    cache=[]
    for w,b in net[1:-1]:
        z=x.copy()
        z[1:,:128]=x[:-1,:128]
        z[0,:128]=0
        y=np.tanh(z@w.T+b)
        cache.append((z,y))
        x=x+.25*y
    w,b=net[-1]
    return x@w.T+b,(f,cache,x)

def ctc(logits,text):
    if not text or any(c not in alphabet[1:] for c in text):
        raise ValueError("Expected lowercase English letters, apostrophes and spaces")
    labels=np.zeros(2*len(text)+1,dtype=int)
    labels[1::2]=[alphabet.index(c) for c in text]
    a=logits.astype('d')
    a-=np.logaddexp.reduce(a,axis=1,keepdims=True)
    emit=a[:,labels]
    skip=(labels[2:]!=0)&(labels[2:]!=labels[:-2])
    alpha=np.full_like(emit,-np.inf)
    alpha[0,:2]=emit[0,:2]
    for t in range(1,len(a)):
        prev=alpha[t-1]
        row=prev.copy()
        row[1:]=np.logaddexp(row[1:],prev[:-1])
        row[2:]=np.logaddexp(row[2:],np.where(skip,prev[:-2],-np.inf))
        alpha[t]=row+emit[t]
    logp=np.logaddexp(*alpha[-1,-2:])
    if not np.isfinite(logp):
        raise ValueError("Too few audio frames for transcript")
    beta=np.full(len(labels),-np.inf)
    beta[-2:]=0
    grad=np.exp(a)
    for t in reversed(range(len(a))):
        np.add.at(grad[t],labels,-np.exp(alpha[t]+beta-logp))
        nxt=beta+emit[t]
        beta=nxt.copy()
        beta[:-1]=np.logaddexp(beta[:-1],nxt[1:])
        beta[:-2]=np.logaddexp(beta[:-2],np.where(skip,nxt[2:],-np.inf))
    return -logp/len(text),(grad/len(text)).astype('f')

def step(net,f,text,lr,warm=False):
    logits,(f,cache,x)=forward(net,f)
    if warm:
        targets=np.zeros(len(f),dtype=int)
        active=np.flatnonzero(f.max(axis=1)>-.5)
        if not len(active):raise ValueError("No signal")
        ids=np.array([alphabet.index(c) for c in text])
        length=active[-1]-active[0]+1
        targets[active[0]:active[-1]+1]=ids[np.arange(length)*len(ids)//length]
        logp=logits-np.logaddexp.reduce(logits,axis=1,keepdims=True)
        loss=-logp[np.arange(len(f)),targets].mean()
        g=np.exp(logp)
        g[np.arange(len(f)),targets]-=1
        g/=len(f)
    else:
        loss,g=ctc(logits,text)
    def update(layer,inp,delta):
        w,b=layer
        dx=delta@w
        w-=lr*(delta.T@inp)
        b-=lr*delta.sum(0)
        return dx
    g=update(net[-1],x,g)
    for layer,(z,y) in zip(net[-2:0:-1],reversed(cache)):
        dz=update(layer,z,.25*g*(1-y*y))
        dz[:-1,:128]=dz[1:,:128].copy()
        dz[-1,:128]=0
        g+=dz
    update(net[0],f,g)
    return loss

def readclip(path):
    with wave.open(str(path)) as w:
        if (w.getnchannels(),w.getframerate(),w.getsampwidth())!=(1,16000,2) or not 0<w.getnframes()<=160000:
            raise ValueError("Use mono 16-bit PCM 16 kHz WAV up to 10 seconds")
        return w.readframes(w.getnframes())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--resume',type=Path)
    args=p.parse_args()
    if args.epochs<1 or args.lr<=0:p.error('Use positive epochs and learning rate')
    net=init()
    if args.resume:
        with np.load(args.resume,allow_pickle=False) as saved:
            for i,v in enumerate(v for pair in net for v in pair):
                v[:]=saved[f'arr_{i}']
    for epoch in range(args.epochs):
        count=0
        total=0
        with args.manifest.open(encoding='utf8') as rows:
            for line in rows:
                row=json.loads(line)
                pcm=readclip(args.manifest.parent/row['audio'])
                total+=step(net,features(pcm),row['text'].strip().lower(),args.lr)
                count+=1
        if not count:raise ValueError('Empty manifest')
        print(epoch+1,total/count,flush=True)
        np.savez(str(args.output)+'.npz',*(v for pair in net for v in pair))
        export(net,args.output)
