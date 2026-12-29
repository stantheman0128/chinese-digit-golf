"""把 vary.py 的練習字套上字形整理 → data/vn{1..4}{d,f}.npz；設定見 CFG（來源配方、拉方、轉正、上限、特徵形狀）"""
import sys;sys.path.insert(0,'src')
import numpy as np
from multiprocessing import Pool
from norm import norm
CFG={'1':('vm',.8,0,1.5,'6,:4'),'2':('vo',.8,0,1.5,'6,:4'),'3':('vm',.5,0,2.5,'4,:6'),'4':('vm',None,0,0,'4,:6')}
def apply(k,X):p=CFG[k][1:4];return X if p[0] is None else norm(X,*p)
def one(a):
    k,m=a;z=np.load(f'data/{CFG[k][0]}{m}.npz');np.savez_compressed(f'data/vn{k}{m}.npz',X=apply(k,z['X']),y=z['y'],Xv=apply(k,z['Xv']),yv=z['yv']);return a
if __name__=='__main__':
    with Pool(8) as P:print(P.map(one,[(k,m) for k in CFG for m in 'df'],chunksize=1))
