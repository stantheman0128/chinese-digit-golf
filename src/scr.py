"""螢幕手寫訓練集 data/scr.npz：生成筆跡 12000＋臺灣人（奇數編號書寫者）變形 6000＋英國紙本 4000（只用訓練書寫者，一半拉寬）"""
import os,sys;sys.path.insert(0,'src')
import numpy as np
from multiprocessing import Pool
from synth import stretch
if __name__=='__main__':
    t=dict(np.load('data/tw.npz'));g=np.load('data/pad_aug.npz');z=np.load('data/zh28.npz');r=np.random.default_rng(11);o=np.where(t['w']%2==1)[0]
    i=np.concatenate([r.permutation(o) for _ in range(6000//len(o)+1)])[:6000]
    with Pool(int(os.environ.get('PROCS',16))) as P:A=np.stack(P.map(stretch,[(t['R'][j],5*10**7+n) for n,j in enumerate(i)],chunksize=100))
    s=r.permutation(len(g['Sy']))[:12000];u=r.permutation(np.where((z['y']<10)&~z['te'])[0])[:2000];q=r.permutation(len(g['Ty']))[:2000]
    X=np.r_[g['S'][s],A,z['X'][u],g['T'][q]];y=np.r_[g['Sy'][s],t['y'][i],z['y'][u],g['Ty'][q]];np.savez_compressed('data/scr.npz',X=X,y=y);print(X.shape,np.bincount(y),'臺灣訓練',len(o),'張',len(np.unique(t['w'][o])),'人；考題',int((t['w']%2==0).sum()),'張',len(np.unique(t['w'][t['w']%2==0])),'人；兩邊重疊',len(set(t['w'][o])&set(t['w'][t['w']%2==0])))
