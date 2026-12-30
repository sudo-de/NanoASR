import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from train import *
import tempfile,sys
rng=np.random.default_rng(123)
pcm=rng.integers(-6000,6000,16000,dtype='i2').tobytes()
f=features(pcm)
net=init()
print('parameters',sum(t.size for pair in net for t in pair))
z=rng.normal(size=(8,29))
loss,g=ctc(z,"aa")
for i,j in [(1,2),(4,0),(5,24)]:
    a=z.copy();a[i,j]+=1e-5
    b=z.copy();b[i,j]-=1e-5
    assert abs((ctc(a,"aa")[0]-ctc(b,"aa")[0])/2e-5-g[i,j])<1e-5
loss=step(net,f,'test',.0001)
logits,_=forward(net,f)
after=ctc(logits,'test')[0]
print('synthetic loss',loss,after)
assert after<loss
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'test.bin'
    export(net,path)
    print('bytes',path.stat().st_size)
    def run(data,*args):
        return subprocess.check_output([exe,str(path),*args],input=data)
    out=np.frombuffer(run(pcm,'--logits'),'<f4').reshape(-1,V)
    error=np.linalg.norm(logits-out)/np.linalg.norm(logits)
    print('relative logit error',error)
    assert error<.05
    # INT4: the engine must reproduce the packed weights, not the float ones.
    path4=Path(tmp)/'int4.bin'
    export(net,path4,int4=True)
    assert path4.stat().st_size==2669296
    def nearest(w):
        s=np.maximum(abs(w).max(1,keepdims=True),1e-8)/7
        return np.rint(w/s).clip(-7,7)*s
    rounded=[(nearest(w),b) if 0<i<=L else (w,b) for i,(w,b) in enumerate(net)]
    want,_=forward(rounded,f)
    got=[np.frombuffer(subprocess.check_output([exe,str(path4),'--logits',*a],input=pcm),'<f4').reshape(-1,V)
         for a in ([],['--scalar'])]
    assert (got[0]==got[1]).all()
    error=np.linalg.norm(want-got[0])/np.linalg.norm(want)
    print('INT4 relative logit error',error)
    assert error<.05
    assert run(bytes(32000),'--gate')==b'\n'
    assert len(run(pcm[:2],'--logits'))==V*4
    if '--bench' in sys.argv:
        for tag,data,flags in [('noise',pcm*60,[]),('silence',bytes(32000*60),['--gate'])]:
            with open(Path(tmp)/'input','w+b') as stream:
                stream.write(data);stream.seek(0)
                # Read Linux peak RSS from inside the executable, avoiding inherited Python RSS.
                print(tag,flush=True)
                subprocess.run([exe,str(path),*flags],stdin=stream,stdout=subprocess.DEVNULL,check=True)
