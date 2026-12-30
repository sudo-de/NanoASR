"""Checks for the mini-batch trainer against train.py and the Rust engine."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from train_commands import *
rng=np.random.default_rng(4)
net=init()
pcm=rng.integers(-6000,6000,(3,RATE)).astype('<i2')
f=batch_features(pcm.astype('f')/32768)
for row,clip in zip(f,pcm):
    want=features(clip.tobytes())
    error=np.linalg.norm(row-want)/np.linalg.norm(want)
    assert error<1e-3,error
print('features match the engine, relative error',error)
texts=['stop','','happy']
logits,saved=batch_forward(net,f)
loss,g=batch_ctc(logits,texts)
for i in (0,2):
    one,_=forward(net,f[i])
    assert np.allclose(one,logits[i],atol=1e-4)
    # train.py divides by the text length, the batch version by the batch size.
    want,grad=ctc(logits[i],texts[i])
    assert np.allclose(grad*len(texts[i])/3,g[i],atol=1e-6)
def total(logits):return batch_ctc(logits,texts)[0]
z=logits.astype('d')
for at in [(0,3,0),(1,7,0),(1,9,5),(2,24,17)]:
    a=z.copy();a[at]+=1e-5
    b=z.copy();b[at]-=1e-5
    assert abs((total(a)-total(b))/2e-5-g[at])<1e-6
print('CTC loss and gradient agree with train.py and finite differences')
grads=batch_backward(net,saved,g)
for layer,at in [(0,(5,9)),(1,(3,100)),(10,(500,130)),(19,(40,7)),(20,(2,300))]:
    w=net[layer][0];old=w[at];h=.02
    w[at]=old+h;up=total(batch_forward(net,f)[0])
    w[at]=old-h;down=total(batch_forward(net,f)[0])
    w[at]=old
    want=(up-down)/(2*h)
    assert abs(want-grads[layer][0][at])<2e-2*abs(want)+1e-4,(layer,want,grads[layer][0][at])
print('backpropagation agrees with finite differences')
