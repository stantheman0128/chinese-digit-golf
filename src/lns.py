"""LNS 字元搜尋：放開一部分字元變成連續權重 → Newton 重擬合 → 依 Schur 補逐一量化回字元（其餘連續權重會自動補償誤差）。"""
import os;os.environ['OPENBLAS_NUM_THREADS']='1'
import sys;sys.path.insert(0,'src')
import numpy as np,time
from golf import CH,book,program,feats
def ce(S,y):
    S=S-S.max(1,keepdims=True);return float(-(S[np.arange(len(y)),y]-np.log(np.exp(S).sum(1))).mean())
def nstep(G,Y,S,W,eps,W0=None):
    """對自由特徵 G 做一步 softmax 迴歸 Newton；回傳新 W 與 Hessian 反矩陣"""
    N,m=G.shape;n=Y.shape[1];S=S-S.max(1,keepdims=True);P=np.exp(S);P/=P.sum(1,keepdims=True)
    g=(G.T@(P-Y)/N).astype(np.float64)+eps*W
    Z=(G[:,:,None]*P[:,None,:]).reshape(N,m*n);H=-(Z.T@Z).astype(np.float64)/N
    A=np.einsum('ij,ik,il->ljk',G,G,P,optimize=True) if m<4 else np.stack([(G*P[:,l:l+1]).T@G for l in range(n)])
    H=H.reshape(m,n,m,n);r=np.arange(n);H[:,r,:,r]+=A/N;H=H.reshape(m*n,m*n);H[np.diag_indices(m*n)]+=eps
    I=np.linalg.inv(H);return W-(I@g.ravel()).reshape(m,n),I
class Prob:
    def __init__(s,F,y,B,eps=2e-4):
        s.G=(F/np.sqrt((F**2).mean())).astype(np.float32);s.y=y;s.n=B.shape[1];s.Y=np.eye(s.n,dtype=np.float32)[y];s.B=B.astype(np.float64);s.eps=eps;s.K=s.G.shape[1]
    def score(s,idx,a):return ce(s.G@(a*s.B[idx]).astype(np.float32),s.y)
    def refit_a(s,idx,a):
        S=s.G@s.B[idx].astype(np.float32);g=a*np.array([.7,.8,.9,.95,1,1.05,1.1,1.25,1.4]);v=[ce(S*np.float32(t),s.y) for t in g];i=int(np.argmin(v));return g[i],v[i]
    def quant(s,idx,free,a,rng,W=None,order='hard',tau=0.,its=1):
        """把 free 內的特徵放開重擬合再逐一量化。idx 其他位置固定。"""
        idx=idx.copy();free=list(free);BB=a*s.B;fx=[k for k in range(s.K) if k not in set(free)]
        base=s.G[:,fx]@BB[idx[fx]].astype(np.float32) if fx else np.zeros((len(s.y),s.n),np.float32)
        W=BB[idx[free]].copy() if W is None else W.copy();first=3
        while free:
            Gf=s.G[:,free]
            for _ in range(its+first):W,I=nstep(Gf,s.Y,base+Gf@W.astype(np.float32),W,s.eps)
            first=0;m=len(free);n=s.n;I4=I.reshape(m,n,m,n);best=[]
            for i in range(m):
                Sk=np.linalg.inv(I4[i,:,i,:]);d=BB-W[i];c=.5*((d@Sk)*d).sum(1);c[len(CH):]=1e9;best.append((c,Sk))
            mn=np.array([c.min() for c,_ in best])
            if order=='hard':i=int(np.argmax(mn))
            elif order=='easy':i=int(np.argmin(mn))
            elif order=='rand':i=int(rng.integers(m))
            else:sv=np.array([np.partition(c,1)[1]-c.min() for c,_ in best]);i=int(np.argmax(sv))
            c,Sk=best[i]
            if tau>0:p=np.exp(-(c-c.min())/tau);ch=int(rng.choice(len(c),p=p/p.sum()))
            else:ch=int(np.argmin(c))
            dl=(BB[ch]-W[i])@Sk;W=W+np.einsum('kjl,l->kj',I4[:,:,i,:],dl)
            idx[free[i]]=ch;base=base+s.G[:,free[i]][:,None]*BB[ch].astype(np.float32);W=np.delete(W,i,0);free.pop(i)
        return idx
def lns(F,y,B,budget=60,a=2.5,seed=0,order='hard',log=0,sizes=(3,12),idx=None,T0=.0,nsub=None):
    rng=np.random.default_rng(seed);t0=time.time()
    if nsub and nsub<len(y):p=rng.permutation(len(y))[:nsub];F,y=F[p],y[p]
    P=Prob(F,y,B)
    if idx is None and P.n>20:   # 類別多時整批 Newton 太大：從全零開始，每次放開 6 個特徵逐批填入字元
        P.B=np.vstack([P.B,np.zeros(P.n)]);idx=np.full(P.K,len(CH));o=rng.permutation(P.K)
        for i in range(0,P.K,6):idx=P.quant(idx,o[i:i+6],a,rng,order=order,tau=1e-4 if seed else 0)
        P.B=P.B[:-1]
    if P.n>20:sizes=(2,8)
    if idx is None:idx=P.quant(rng.integers(0,len(CH),P.K),range(P.K),a,rng,W=np.zeros((P.K,P.n)),order=order,tau=1e-4 if seed else 0)
    a,c=P.refit_a(idx,a);best=(c,idx.copy(),a);t1=time.time()-t0;n=0;last=time.time();ini=c
    while time.time()-t0<budget:
        m=int(rng.integers(*sizes));r=rng.random()
        if r<.4:s=rng.integers(0,P.K);fr=[(s+j)%P.K for j in range(m)]
        else:fr=list(rng.choice(P.K,m,replace=False))
        i2=P.quant(idx,fr,a,rng,order=rng.choice(['hard','rand','regret']),tau=float(rng.choice([0,1e-4,5e-4])));n+=1
        c2=P.score(i2,a);T=T0*max(0,1-(time.time()-t0)/budget)
        if c2<c-1e-9 or (T>0 and rng.random()<np.exp((c-c2)/T)):
            idx=i2;c=c2
            if c<best[0]:a,c=P.refit_a(idx,a);best=(c,idx.copy(),a)
        if log and time.time()-last>log:last=time.time();print(f'   {time.time()-t0:.0f}s n={n} cur={c:.4f} best={best[0]:.4f} a={a:.2f}',flush=True)
    return dict(W=''.join(chr(CH[i]) for i in best[1]),idx=best[1],a=best[2],ce=best[0],init=ini,t_init=t1,n=n)
