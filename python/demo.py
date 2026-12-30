from train import *
words=['yes','no','go','stop']
voices=['slt','awb','rms','kal','kal16']
def speech(word,voice):
    return subprocess.check_output(['ffmpeg','-loglevel','error','-f','lavfi','-i',f'flite=text={word}:voice={voice}','-ar','16000','-f','s16le','-'])
def decode(x):
    return ''.join(alphabet[t] for i,t in enumerate(x) if t and (not i or x[i-1]!=t))
data=[(voice,word,speech(word,voice)) for voice in voices for word in words]
if __name__=='__main__':
    net=init()
    examples=[(features(pcm),word) for voice,word,pcm in data if voice in voices[:3]]
    rng=np.random.default_rng(5)
    for epoch in range(120):
        rng.shuffle(examples)
        losses=[step(net,f,w,.01 if epoch<40 else .001, warm=epoch<40) for f,w in examples]
        if epoch%10==9:
            print(epoch+1,np.mean(losses),[decode(forward(net,f)[0].argmax(1)) for f,w in examples],flush=True)
    model=str(Path(__file__).resolve().parents[1]/'models'/'demo.bin')
    export(net,model)
    for voice,word,pcm in data:
        pred=subprocess.check_output([exe,model],input=pcm,stderr=subprocess.DEVNULL)
        print(voice,word,pred.decode().strip() or '<blank>')
