"""字形整理：28x28 → 28x28，把歪的轉正一部分、太寬或太瘦的拉近正方形，再置中。只用一次雙線性取樣，方便照搬到 JS。"""
import numpy as np
def angle(x):   # 橫筆平均斜幾度（右下為正）：只看偏上下方向的邊緣
    gy,gx=np.gradient(x);w=np.hypot(gx,gy);h=np.abs(gy)>1.2*np.abs(gx);t=np.arctan(gx[h]/gy[h]);v=w[h]
    return 0. if v.sum()<1e-6 else -(t*v).sum()/v.sum()          # 弧度
def norm(X,p,ds,cap=2.):
    o=np.zeros((len(X),28,28),np.uint8);G=np.arange(28.);yy,xx=np.meshgrid(G,G,indexing='ij')
    for i,x in enumerate(np.asarray(X,float)):
        a=angle(x)*ds;c,s=np.cos(a),np.sin(a);m=x>64;w=x[m];Y,Xx=np.nonzero(m)
        if not len(w):continue
        u=Xx*c+Y*s;v=-Xx*s+Y*c;u0,u1,v0,v1=u.min(),u.max(),v.min(),v.max();W,H=u1-u0+1,v1-v0+1
        q=min(cap,(max(W,H)/min(W,H))**p);L=20/max(W,H);sx,sy=(L*q,L) if W<H else (L,L*q)   # 只放大短邊
        cu,cv=(u*w).sum()/w.sum(),(v*w).sum()/w.sum()
        ox=np.clip(13.5-(cu-u0+.5)*sx,0,28-W*sx) ;oy=np.clip(13.5-(cv-v0+.5)*sy,0,28-H*sy)   # 重心置中，但外框不出界
        U=(xx+.5-ox)/sx+u0-.5;V=(yy+.5-oy)/sy+v0-.5;A=U*c-V*s;B=U*s+V*c
        x0=np.floor(A).astype(int);y0=np.floor(B).astype(int);fx,fy=A-x0,B-y0;P=np.pad(x,2);g=lambda r,k:P[np.clip(r+2,0,31),np.clip(k+2,0,31)]
        z=(g(y0,x0)*(1-fx)+g(y0,x0+1)*fx)*(1-fy)+(g(y0+1,x0)*(1-fx)+g(y0+1,x0+1)*fx)*fy;o[i]=np.floor(z/z.max()*255+.5)
    return o
