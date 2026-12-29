"""加強變形的練習字：傾斜、筆畫間距與長短、寬窄。py src/vary.py → data/v{o,m,h}{d,f}.npz
o＝原本 scr 的配方，m＝中等，h＝強；d＝先留下一半的臺灣練習書寫者當驗證（選配方用），f＝正式練習。考題書寫者（偶數編號）完全不碰。"""
import os,sys;sys.path.insert(0,'src')
import numpy as np
from PIL import Image
from multiprocessing import Pool
import prep
from synth import V,N,smooth,rot,draw,stretch
#        整體傾斜 寬窄  歪斜  單筆長短 ｜ 臺灣字：傾斜 寬窄
CFG=dict(m=(7,.28,.15,.18,7,.28),h=(11,.38,.2,.25,10,.36))
def syn(a):
    c,sd,k=a;t,asp,sh,ln,_,_=CFG[k];r=np.random.default_rng(sd);b=V[N[c]][r.integers(len(V[N[c]]))];S=[]
    G=rot(np.deg2rad(r.normal(0,t)))@np.array([[np.exp(r.normal(0,asp)),r.normal(0,sh)],[0,1]])
    for s in b:
        p=np.array(s,float);L=np.linalg.norm(p.max(0)-p.min(0));m=p.mean(0);f=min(1,L/40+.35)
        S.append(m+(p-m)@rot(np.deg2rad(r.normal(0,7))).T*np.exp(r.normal(0,ln))+r.normal(0,3.6*f,2)+r.normal(0,1.6*f,p.shape))
    if r.random()<.2 and len(S)>1:i=r.integers(len(S)-1);S[i]=np.vstack([S[i],S[i+1][:1]])
    return prep.mnistify(draw([(smooth(p) if r.random()<.8 else p)@G.T for p in S],r.uniform(.022,.06)))
def tw(a):
    x,sd,k=a
    if k=='o':return stretch((x,sd))
    t,s=CFG[k][4:];r=np.random.default_rng(sd);h,w=64,max(16,round(64*np.exp(r.normal(.05,s))));B=np.pad(np.asarray(Image.fromarray(x).resize((w,h),Image.BILINEAR),np.float32),24);H,W=B.shape
    M=rot(np.deg2rad(r.normal(0,t)))@np.array([[1,r.normal(0,.12)],[0,1]]);m=np.array([W/2,H/2]);o=m-M@m
    return prep.mnistify(np.asarray(Image.fromarray(B).transform((W,H),Image.AFFINE,(*M[0],o[0],*M[1],o[1]),Image.BILINEAR),float))
if __name__=='__main__':
    t=dict(np.load('data/tw.npz'));g=np.load('data/pad_aug.npz');z=np.load('data/zh28.npz');Sall,Sy,T,Ty=g['S'],g['Sy'],g['T'],g['Ty']
    with Pool(int(os.environ.get('PROCS',16))) as P:
        for k in 'omh':
            for mode in 'df':
                r=np.random.default_rng(11);odd=t['w']%2==1;hold=odd&(t['w']%4==1);o=np.where(odd&~hold if mode=='d' else odd)[0]
                i=np.concatenate([r.permutation(o) for _ in range(6000//len(o)+1)])[:6000]
                A=np.stack(P.map(tw,[(t['R'][j],5*10**7+n,k) for n,j in enumerate(i)],chunksize=100))
                s=r.permutation(len(Sy))[:12000];u=r.permutation(np.where((z['y']<10)&~z['te'])[0])[:2000];q=r.permutation(len(Ty))[:2000]
                B,by=(Sall[s],Sy[s]) if k=='o' else (np.stack(P.map(syn,[(n%10,9*10**7+n,k) for n in range(12000)],chunksize=100)),np.arange(12000)%10)
                X=np.r_[B,A,z['X'][u],T[q]];y=np.r_[by,t['y'][i],z['y'][u],Ty[q]]
                e=hold if mode=='d' else t['w']%2==0;np.savez_compressed(f'data/v{k}{mode}.npz',X=X.astype(np.uint8),y=y,Xv=t['X'][e],yv=t['y'][e])
                print(k,mode,X.shape,'練習書寫者',len(np.unique(t['w'][o])),'驗證',int(e.sum()),flush=True)
                if mode=='f':Image.fromarray(np.vstack([np.hstack(list(B[by==c][:8])+list(A[t['y'][i]==c][:8])) for c in range(10)]).astype(np.uint8)).resize((1344,840),0).save(f'out/view_v{k}.png')
