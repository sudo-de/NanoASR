"""Linux CPU and RSS comparison. Run after make all."""
import subprocess as sp
import statistics as stats
import resource, tempfile, re, platform
import numpy as np

import os
rust=os.getenv('NANOASR_BIN','./target/release/nanoasr')
engines={'C':['./target/nano','models/demo.bin'],'Rust':[rust,'models/demo.bin'],'Portable':[rust,'models/demo.bin','--scalar']}

def run(cmd,data):
    return sp.run(cmd,input=data,capture_output=True,check=True).stdout

def check(data,flags=()):
    outputs=[run(cmd+list(flags),data) for cmd in engines.values()]
    assert outputs[0]==outputs[1]==outputs[2],outputs
    return outputs[0].decode().strip()

def usage():
    v=resource.getrusage(resource.RUSAGE_CHILDREN)
    return v.ru_utime+v.ru_stime

def benchmark(label,pcm,flags):
    values={k:[] for k in engines}
    with tempfile.TemporaryFile() as f:
        f.write((pcm*(1920000//len(pcm)+1))[:1920000])
        f.flush()
        names=list(engines)
        for trial in range(6):
            for name in names:
                f.seek(0)
                start=usage()
                p=sp.run(engines[name]+flags,stdin=f,stdout=sp.DEVNULL,stderr=sp.PIPE,check=True)
                elapsed=usage()-start
                rss=int(re.search(rb'VmHWM:\s+(\d+)',p.stderr)[1])
                if trial:values[name].append((elapsed,rss))
            names=names[1:]+names[:1]
    for name,runs in values.items():
        print(label,name,'median CPU seconds %.5f, median peak RSS %d KiB'%tuple(map(stats.median,zip(*runs))))

print(platform.system(),platform.machine(),sp.check_output(['rustc','--version'],text=True).strip())
print(sp.check_output(['cc','--version'],text=True).splitlines()[0])
clips=[]
for voice in ['slt','awb','rms','kal','kal16']:
    for word in ['yes','no','go','stop']:
        data=sp.check_output(['ffmpeg','-loglevel','error','-f','lavfi','-i',
                f'flite=text={word}:voice={voice}','-ar','16000','-f','s16le','-'])
        clips.append(data)
        print(voice,word,check(data))
print('All 20 transcripts match between C and both Rust modes.')
assert check(bytes(32000),['--gate'])==''
check(clips[0]+bytes(32000)+clips[1],['--gate'])
check(b'\x00\x80')
for data in (b'',b'x'):
    assert sp.run([rust,'models/demo.bin'],input=data,capture_output=True).returncode
assert sp.run([rust,'Cargo.toml'],input=clips[0],capture_output=True).returncode
pcm=b''.join(clips)
a,b,c=[run(cmd+['--logits'],pcm) for cmd in engines.values()]
assert b==c
for kind,ref,actual in [('logits',a,b),('features',run(['./target/nano','--features'],pcm),run([rust,'--features'],pcm))]:
    x,y=[np.frombuffer(s,'<f4') for s in (ref,actual)]
    err=np.linalg.norm(x-y)/np.linalg.norm(x)
    print(kind,'C vs Rust relative L2 error',err)
    assert err<0.01
print(sp.run(engines['Rust'],input=clips[0],capture_output=True).stderr.decode().splitlines()[0])
benchmark('speech',b''.join(clips[:4]),[])
benchmark('silence',bytes(32000),['--gate'])
