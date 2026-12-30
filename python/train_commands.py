"""Train on Google Speech Commands v0.02 with mini-batches. One CPU thread.

Uses the dataset's own speaker-disjoint validation and testing lists. Model
selection sees validation clips only. Testing clips are written to a manifest
for batch_evaluate.py and never read here.
"""
from train import *          # sets the single-thread limits before NumPy loads
import time

RATE=16000

def bands():
    tau=2*np.pi
    n=np.arange(400)
    window=.5-.5*np.cos(tau*n/399)
    hz=700*(11**(np.arange(1,41)/41)-1)
    angle=np.outer(n,tau*hz/RATE)
    return (window[:,None]*np.cos(angle)).astype('f'),(window[:,None]*np.sin(angle)).astype('f')
COS,SIN=bands()

def batch_features(pcm):
    """Same features as the Rust engine for (clips, 16000) float samples in +-1."""
    x=np.concatenate([np.zeros((len(pcm),240),'f'),pcm],1)
    frames=np.lib.stride_tricks.sliding_window_view(x,400,axis=1)[:,::160]
    flat=frames.reshape(-1,400)
    power=(flat@COS)**2+(flat@SIN)**2
    return (np.log1p(1000*power)*.2-1).reshape(len(pcm),-1,160)

def batch_forward(net,f):
    w,b=net[0]
    x=f@w.T+b
    cache=[]
    for w,b in net[1:-1]:
        z=x.copy()
        z[:,1:,:128]=x[:,:-1,:128]
        z[:,0,:128]=0
        y=np.tanh(z@w.T+b)
        cache.append((z,y))
        x=x+.25*y
    w,b=net[-1]
    return x@w.T+b,(f,cache,x)

def batch_backward(net,saved,g):
    f,cache,x=saved
    grads=[]
    def layer(pair,inp,delta):
        flat=delta.reshape(-1,delta.shape[-1])
        grads.append((flat.T@inp.reshape(-1,inp.shape[-1]),flat.sum(0)))
        return delta@pair[0]
    g=layer(net[-1],x,g)
    for pair,(z,y) in zip(net[-2:0:-1],reversed(cache)):
        dz=layer(pair,z,.25*g*(1-y*y))
        dz[:,:-1,:128]=dz[:,1:,:128].copy()
        dz[:,-1,:128]=0
        g=g+dz
    layer(net[0],f,g)
    return grads[::-1]

def batch_ctc(logits,texts):
    """Mean CTC loss per clip and its gradient. Empty texts mean all blank."""
    n,t,_=logits.shape
    size=2*max(map(len,texts))+1
    labels=np.zeros((n,size),int)
    for row,text in zip(labels,texts):
        row[1:2*len(text)+1:2]=[alphabet.index(c) for c in text]
    ends=np.array([2*len(s) for s in texts])
    a=logits.astype('d')
    a-=np.logaddexp.reduce(a,axis=2,keepdims=True)
    emit=np.take_along_axis(a,np.repeat(labels[:,None],t,1),2)
    outside=np.arange(size)>ends[:,None]
    emit[np.repeat(outside[:,None],t,1)]=-np.inf
    skip=np.where((labels[:,2:]!=0)&(labels[:,2:]!=labels[:,:-2]),0,-np.inf)
    alpha=np.full_like(emit,-np.inf)
    alpha[:,0,:2]=emit[:,0,:2]
    for i in range(1,t):
        row=alpha[:,i-1].copy()
        row[:,1:]=np.logaddexp(row[:,1:],alpha[:,i-1,:-1])
        row[:,2:]=np.logaddexp(row[:,2:],alpha[:,i-1,:-2]+skip)
        alpha[:,i]=row+emit[:,i]
    index=np.arange(n)
    last=alpha[index,-1,ends]
    before=np.where(ends>0,alpha[index,-1,np.maximum(ends-1,0)],-np.inf)
    logp=np.logaddexp(last,before)
    if not np.isfinite(logp).all():
        raise ValueError('Too few audio frames for transcript')
    beta=np.full((n,size),-np.inf)
    beta[index,ends]=0
    beta[index,np.maximum(ends-1,0)]=0
    grad=np.exp(a)
    clip=np.repeat(index[:,None],size,1)
    for i in reversed(range(t)):
        np.add.at(grad,(clip,i,labels),-np.exp(alpha[:,i]+beta-logp[:,None]))
        nxt=beta+emit[:,i]
        beta=nxt.copy()
        beta[:,:-1]=np.logaddexp(beta[:,:-1],nxt[:,1:])
        beta[:,:-2]=np.logaddexp(beta[:,:-2],nxt[:,2:]+skip)
    return -logp.mean(),(grad/n).astype('f')

def greedy(logits):
    best=logits.argmax(-1)
    return [''.join(alphabet[k] for i,k in enumerate(row) if k and (not i or row[i-1]!=k)) for row in best]

def load(root):
    """Split by the official lists. Speaker is the file name prefix."""
    listed={name:set((root/f'{name}_list.txt').read_text().split()) for name in ('validation','testing')}
    split={'train':[],'validation':[],'testing':[]}
    for path in sorted(root.glob('[a-z]*/*.wav')):
        key=f'{path.parent.name}/{path.name}'
        part=next((name for name in listed if key in listed[name]),'train')
        split[part].append(key)
    speakers={part:{speaker(k) for k in keys} for part,keys in split.items()}
    for a,b in (('train','validation'),('train','testing'),('validation','testing')):
        if speakers[a]&speakers[b]:raise ValueError(f'Speakers shared by {a} and {b}')
    return split

def speaker(key):
    return key.split('/')[1].split('_')[0]

def audio(root,keys):
    out=np.zeros((len(keys),RATE),'<i2')
    for row,key in zip(out,keys):
        pcm=np.frombuffer(readclip(root/key),'<i2')[:RATE]
        row[:len(pcm)]=pcm
    return out

def write_manifest(root,keys,path):
    with open(path,'w',encoding='utf8') as f:
        for key in keys:
            f.write(json.dumps({'id':key,'speaker':speaker(key),'audio':str((root/key).resolve()),
                                'text':key.split('/')[0]})+'\n')

def augment(pcm,noise,rng):
    """Shift up to 100 ms, change gain and add recorded background noise."""
    out=np.zeros(pcm.shape,'f')
    for row,clip in zip(out,pcm):
        s=int(rng.integers(-1600,1601))
        clip=clip.astype('f')/32768*np.float32(10**rng.uniform(-.5,.25))
        if s>=0:row[s:]=clip[:RATE-s]
        else:row[:s]=clip[-s:]
        if rng.random()<.7:
            source=noise[rng.integers(len(noise))]
            at=rng.integers(len(source)-RATE)
            row+=source[at:at+RATE]*np.float32(rng.uniform(0,.25))
    return out.clip(-1,1)

def accuracy(net,pcm,words):
    good=0
    for i in range(0,len(pcm),256):
        logits,_=batch_forward(net,batch_features(pcm[i:i+256].astype('f')/32768))
        good+=sum(a==b for a,b in zip(greedy(logits),words[i:i+256]))
    return good/len(pcm)

def fake_int4(net):
    """Rounded copy of the residual weights, for quantization-aware training."""
    out=[]
    for i,(w,b) in enumerate(net):
        if 0<i<=L:
            s=np.maximum(abs(w).max(1,keepdims=True),1e-8)/7
            w=np.rint(w/s)*s
        out.append((w,b))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dataset',type=Path,help='unpacked speech_commands_v0.02 folder')
    p.add_argument('output',type=Path,help='new folder for models and manifests')
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--resume',type=Path,help='float checkpoint (.npz)')
    p.add_argument('--int4',action='store_true',help='train through INT4 rounding and export INT4')
    p.add_argument('--limit',type=int,help='use only this many training clips, for smoke tests')
    args=p.parse_args()
    args.output.mkdir(parents=True)
    rng=np.random.default_rng(args.seed)
    split=load(args.dataset)
    keys=split['train']
    if args.limit:keys=[keys[i] for i in rng.permutation(len(keys))[:args.limit]]
    write_manifest(args.dataset,keys,args.output/'train.jsonl')
    write_manifest(args.dataset,split['validation'],args.output/'validation.jsonl')
    write_manifest(args.dataset,split['testing'],args.output/'test.jsonl')
    pcm=audio(args.dataset,keys)
    words=[k.split('/')[0] for k in keys]
    vpcm=audio(args.dataset,split['validation'])
    vwords=[k.split('/')[0] for k in split['validation']]
    noise=[]
    for path in sorted(args.dataset.glob('_background_noise_/*.wav')):
        with wave.open(str(path)) as w:
            noise.append(np.frombuffer(w.readframes(w.getnframes()),'<i2').astype('f')/32768)
    print({k:len(v) for k,v in split.items()},'training on',len(keys),flush=True)
    net=init(args.seed)
    if args.resume:
        with np.load(args.resume,allow_pickle=False) as saved:
            for i,v in enumerate(v for pair in net for v in pair):v[:]=saved[f'arr_{i}']
    params=[v for pair in net for v in pair]
    m=[np.zeros_like(v) for v in params]
    s=[np.zeros_like(v) for v in params]
    steps=args.epochs*(len(keys)//args.batch)
    count=0
    best=-1
    for epoch in range(args.epochs):
        start=time.process_time()
        total=0
        order=rng.permutation(len(keys))
        for i in range(0,len(order)-args.batch+1,args.batch):
            pick=np.sort(order[i:i+args.batch])
            x=augment(pcm[pick],noise,rng)
            texts=[words[k] for k in pick]
            for k in np.flatnonzero(rng.random(len(pick))<.03):
                # Noise alone should decode to nothing.
                source=noise[rng.integers(len(noise))]
                at=rng.integers(len(source)-RATE)
                x[k]=source[at:at+RATE]*rng.uniform(0,1)
                texts[k]=''
            used=fake_int4(net) if args.int4 else net
            logits,saved=batch_forward(used,batch_features(x))
            loss,g=batch_ctc(logits,texts)
            grads=[v for pair in batch_backward(used,saved,g) for v in pair]
            norm=float(np.sqrt(sum(float(np.vdot(v,v)) for v in grads)))
            clip=min(1,5/(norm+1e-6))
            count+=1
            lr=args.lr*min(1,count/200)*(.5+.5*np.cos(np.pi*count/steps))
            fix=lr*np.sqrt(1-.999**count)/(1-.9**count)
            for v,d,a,b in zip(params,grads,m,s):
                d*=clip
                a*=.9;a+=.1*d
                b*=.999;b+=.001*d*d
                v-=np.float32(fix)*a/(np.sqrt(b)+1e-8)
            total+=loss
        acc=accuracy(fake_int4(net) if args.int4 else net,vpcm,vwords)
        print(f'epoch {epoch+1} loss {total/max(1,len(order)//args.batch):.4f} validation {acc:.4f} '
              f'cpu {time.process_time()-start:.0f}s',flush=True)
        if acc>best:
            best=acc
            np.savez(args.output/'model.npz',*params)
            export(net,args.output/('int4.bin' if args.int4 else 'int8.bin'),int4=args.int4)
