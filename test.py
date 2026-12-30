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
    assert run(bytes(32000),'--gate')==b'\n'
    assert len(run(pcm[:2],'--logits'))==V*4
    if '--bench' in sys.argv:
        for tag,data,flags in [('noise',pcm*60,[]),('silence',bytes(32000*60),['--gate'])]:
            with open(Path(tmp)/'input','w+b') as stream:
                stream.write(data);stream.seek(0)
                # Read Linux peak RSS from inside the executable, avoiding inherited Python RSS.
                print(tag,flush=True)
                subprocess.run([exe,str(path),*flags],stdin=stream,stdout=subprocess.DEVNULL,check=True)
