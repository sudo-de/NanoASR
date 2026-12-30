// Linux, little-endian. Reads signed 16-bit mono 16 kHz PCM from stdin.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#define D 512
#define L 19
#define V 29
#define SIZE (8+D*(160+8)+L*D*(D+8)+V*(D+8))
static float memory[L][D/4],window[400],coef[40],wavebuf[400];
static const unsigned char *weights;
static void features(int16_t *s,float *out){
    for(int t=0;t<4;t++){
        memmove(wavebuf,wavebuf+160,240*sizeof(float));
        for(int i=0;i<160;i++)wavebuf[240+i]=s[t*160+i]/32768.f;
        float frame[400];
        for(int i=0;i<400;i++)frame[i]=wavebuf[i]*window[i];
        for(int j=0;j<40;j++){
            float a=0,b=0;
            for(int i=0;i<400;i++){
                float c=frame[i]+coef[j]*a-b;
                b=a;a=c;
            }
            *out++=log1pf(1000.f*fmaxf(0,a*a+b*b-coef[j]*a*b))*.2f-1.f;
        }
    }
}
static const unsigned char *dense(const unsigned char *p,float *x,int n,float *y,int m){
    int16_t q[D];float peak=1e-6f;
    for(int i=0;i<n;i++)if(fabsf(x[i])>peak)peak=fabsf(x[i]);
    float step=peak/2047;
    for(int i=0;i<n;i++)q[i]=lrintf(x[i]/step);
    const float *scale=(const float *)p,*bias=scale+m;
    const int8_t *w=(const int8_t *)(bias+m);
    for(int j=0;j<m;j++,w+=n){
        int sum=0;
        for(int i=0;i<n;i++)sum+=q[i]*w[i];
        y[j]=sum*(scale[j]*step)+bias[j];
    }
    return (const unsigned char *)w;
}
static int predict(float *f,float *logits){
    float x[D],y[D],z[D];
    const unsigned char *p=dense(weights+8,f,160,x,D);
    for(int l=0;l<L;l++){
        for(int i=0;i<D;i++){
            float a=x[i];
            if(i<D/4){a=memory[l][i];memory[l][i]=x[i];}
            z[i]=a;
        }
        p=dense(p,z,D,y,D);
        for(int i=0;i<D;i++)x[i]+=.25f*tanhf(y[i]);
    }
    dense(p,x,D,logits,V);
    int best=0;
    for(int i=1;i<V;i++)if(logits[i]>logits[best])best=i;
    return best;
}
int main(int argc,char **argv){
    if(argc<2||argc>3){fprintf(stderr,"nano --features | nano MODEL [--logits|--gate]\n");return 2;}
    int feat=!strcmp(argv[1],"--features"),raw=argc==3&&!strcmp(argv[2],"--logits");
    int gate=argc==3&&!strcmp(argv[2],"--gate");
    if(argc==3&&(feat||(!raw&&!gate)))return 2;
    if(!feat){
        int fd=open(argv[1],O_RDONLY);struct stat st;
        if(fd<0||fstat(fd,&st)||st.st_size!=SIZE){fprintf(stderr,"Missing or invalid model\n");return 1;}
        weights=mmap(NULL,SIZE,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        if(weights==MAP_FAILED||memcmp(weights,"NANO0001",8))return 1;
    }
    for(int i=0;i<400;i++)window[i]=.5f-.5f*cosf(6.2831853f*i/399);
    for(int i=0;i<40;i++)coef[i]=2*cosf(6.2831853f*(700*(powf(11,(i+1)/41.f)-1))/16000);
    int16_t s[640];float f[160],logits[V];size_t n,total=0,active=0;
    int last=0,hang=0;clock_t start=clock();
    while((n=fread(s,2,640,stdin))){
        total+=n;memset(s+n,0,2*(640-n));
        if(gate){
            int peak=0;
            for(int i=0;i<640;i++)if(abs(s[i])>peak)peak=abs(s[i]);
            if(peak>=120)hang=6;
            else if(hang)hang--;
            else {
                if(last!=-1){memset(memory,0,sizeof memory);memset(wavebuf,0,sizeof wavebuf);}
                last=-1;continue;
            }
        }
        active++;
        features(s,f);
        if(feat){fwrite(f,sizeof f,1,stdout);continue;}
        int token=predict(f,logits);
        if(raw)fwrite(logits,sizeof logits,1,stdout);
        else if(token&&last!=token){putchar("_ abcdefghijklmnopqrstuvwxyz'"[token]);fflush(stdout);}
        last=token;
    }
    if(!feat&&!raw)putchar('\n');
    fprintf(stderr,"samples=%zu active_blocks=%zu cpu_seconds=%.5f\n",total,active,(double)(clock()-start)/CLOCKS_PER_SEC);
    FILE *status=fopen("/proc/self/status","r");char line[256];
    if(status){while(fgets(line,sizeof line,status))if(!strncmp(line,"VmHWM:",6))fputs(line,stderr);fclose(status);}
    return ferror(stdin)||ferror(stdout)||!total;
}
