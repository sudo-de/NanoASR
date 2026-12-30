"""Benchmark the supplied weights on a repeated synthetic speech stream."""
import subprocess,tempfile
from pathlib import Path
def main():
    block=b''.join(subprocess.check_output(['ffmpeg','-loglevel','error','-f','lavfi','-i',
        'flite=text='+w+':voice=slt','-ar','16000','-f','s16le','-']) for w in ['yes','no','go','stop'])
    for label,data,args in [('speech',block,[]),('silence',bytes(32000),['--gate'])]:
        print(label,flush=True)
        with tempfile.TemporaryFile() as fp:
            fp.write((data*(1920000//len(data)+1))[:1920000])
            fp.seek(0)
            subprocess.run(['./target/nano','models/demo.bin',*args],stdin=fp,stdout=subprocess.DEVNULL,check=True)
if __name__=='__main__':main()
