"""py -X utf8 demo/music.py：用 numpy 合成原創配樂（五聲音階撥弦＋低音＋輕打點），換進 demo/chinese-digits.mp4（加 --en 換英文版）；沒有使用任何現成音樂或取樣"""
import subprocess,sys,wave
from pathlib import Path
import numpy as np
from numba import njit
R=Path(__file__).parent;W=R/'work';W.mkdir(exist_ok=True);SR=48000;DUR=31.;n=int(SR*DUR);L=np.zeros(n+SR*6);Q=np.zeros_like(L);r=np.random.default_rng(7)
B=.54;T0=21.87-40*B            # 拍子對齊「零到九」每認出一個字的瞬間
SC=(5.2,9.2,13,17.6,21.6,27.1)  # 換場
hz=lambda m:440*2**((m-69)/12)
@njit
def ks(b,m,d):
    o=np.empty(m);k=len(b);p=0.
    for i in range(m):
        v=b[i%k];o[i]=v;b[i%k]=d*(.5*v+.5*b[(i+1)%k])
    return o
def add(t,x,g,pan=0.):
    i=int(t*SR)
    if 0<=i<n:L[i:i+len(x)]+=x*g*np.sqrt((1-pan)/2);Q[i:i+len(x)]+=x*g*np.sqrt((1+pan)/2)
def pluck(t,m,g=.3,pan=0.,s=2.4):
    k=round(SR/hz(m)-.5);b=r.uniform(-1,1,k);b=np.convolve(np.r_[b,b,b],np.ones(5)/5,'same')[k:2*k];x=ks(b,int(s*SR),.9975);x[-2000:]*=np.linspace(1,0,2000);x[:60]*=np.linspace(0,1,60);add(t,x-x.mean(),g,pan)
def tone(t,m,s,g,a=.02,pan=0.):
    u=np.arange(int(s*SR))/SR;e=np.minimum(u/a,1)*np.minimum((s-u)/min(.5,s/2),1);add(t,(np.sin(2*np.pi*hz(m)*u)+.25*np.sin(4*np.pi*hz(m)*u))*e,g,pan)
def tick(t,g=.05,pan=0.):u=np.arange(int(.05*SR))/SR;x=r.normal(0,1,len(u));add(t,np.diff(x,prepend=0)*np.exp(-u*110),g,pan)
def drum(t,g=.35):u=np.arange(int(.3*SR))/SR;add(t,np.sin(2*np.pi*(50*u+5*(1-np.exp(-u*28))))*np.exp(-u*13),g)
CH=[(38,(62,66,69,74)),(35,(59,62,66,71)),(43,(62,67,71,74)),(45,(64,69,71,76))]  # D Bm G A
for i in range(-1,42):
    t=T0+i*B
    if not 0<=t<27:continue
    b,c=CH[(i//4)%4];busy=t>5
    if i%4==0:tone(t,b,4*B,.16,.03);[tone(t,m-12,4*B+.3,.022,.5,p) for m,p in zip(c,(-.5,.5,-.2,.3))]
    if busy and i%2==0:drum(t)
    if busy and i%2:tick(t,.07,.2)
    if t<21:
        for j in range(2 if busy else 1):pluck(t+j*B/2,c[(i*2+j*3)%4]+(12 if (i+j)%5==4 else 0),.24 if j==0 else .16,.35*(-1)**(i+j))
        if t>13:tick(t+B/2,.035,-.3)
for t,m in zip((.55,1.0,2.1,3.0),(74,78,81,86)):pluck(t,m,.26)         # 「六」的四筆
for t in SC:drum(t,.4);pluck(t,86,.16,.4);pluck(t+.07,90,.12,-.4)
for k,m in enumerate((62,64,66,69,71,74,76,78,81,86)):pluck(T0+(40+k)*B,m,.42,(k-4.5)/12);pluck(T0+(40+k)*B,m-12,.2)
for k,m in enumerate((50,57,62,66,69,74,78,81,86)):pluck(27.1+k*.06,m,.3,(k-4)/8,3.6)
tone(27.1,38,3.6,.2,.02)
S=np.stack([L,Q])
for d,g in((.031,.18),(.047,.14),(.083,.1),(.131,.07)):  # 簡單空間感
    k=int(d*SR);S[:,k:]+=g*S[::-1,:-k]
S=S[:,:n];S[:,-int(1.2*SR):]*=np.linspace(1,0,int(1.2*SR))**1.5;S/=abs(S).max()/.8
with wave.open(str(W/'music.wav'),'wb') as f:f.setnchannels(2);f.setsampwidth(2);f.setframerate(SR);f.writeframes((S.T*32767).astype('<i2').tobytes())
v=R/('chinese-digits-en.mp4' if '--en' in sys.argv else 'chinese-digits.mp4');o=W/'mixed.mp4'
subprocess.run(['ffmpeg','-y','-v','error','-i',str(v),'-i',str(W/'music.wav'),'-map','0:v','-map','1:a','-c:v','copy','-af','loudnorm=I=-16:TP=-1.5:LRA=11','-ar','48000','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',str(o)],check=True);v.write_bytes(o.read_bytes());print(v,v.stat().st_size//1024,'KB')
