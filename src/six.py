import sys,json,glob,numpy as np;sys.path.insert(0,'src')
from PIL import Image,ImageDraw
from prep import mnistify
def render(S,lw=15):
    im=Image.new('L',(440,440));d=ImageDraw.Draw(im)
    for s in S:
        d.line([tuple(p) for p in s],fill=255,width=lw,joint='curve')
        for p in s:d.ellipse([p[0]-lw/2,p[1]-lw/2,p[0]+lw/2,p[1]+lw/2],fill=255)
    return mnistify(np.asarray(im,float))
raw=[[(220,112),(365,212),(388,215)],[(155,220),(240,227),(333,231),(460,231),(480,228)],[(264,263),(250,290),(195,360),(153,402)],[(374,275),(480,402),(520,432),(546,441)]]
U=[[((x-31)*440/603,(y-19)*440/603) for x,y in s] for s in raw];x=render(U)
N='零一二三四五六七八九'
if __name__=='__main__':
    for f in sorted(glob.glob('out/evo_zh28_final_*.json')):
        q=json.load(open(f));ns={'X':x.astype(float)};exec(q['prog'],ns);print(q['bytes'],N[int(ns['p'])])
    z=np.load('data/zh28.npz');m=~z['te'];X,y=z['X'][m],z['y'][m]
    S6=X[y==6];S9=X[y==9];my=render(json.load(open('src/pad_strokes.json',encoding='utf8'))['六'])
    bb=lambda a:(lambda r,c:(r[-1]-r[0]+1,c[-1]-c[0]+1))(np.where((a>60).any(1))[0],np.where((a>60).any(0))[0])
    print('資料集六的高寬 中位',np.median([bb(a) for a in S6],0),'使用者',bb(x),'我的',bb(my))
    d=((S6.astype(float)-x)**2).sum((1,2))**.5;print('最像的六距離',np.sort(d)[:3].round(),'六彼此最近距離中位',np.median([np.sort(((S6[::20].astype(float)-a)**2).sum((1,2))**.5)[1] for a in S6[::20].astype(float)]).round())
    G=np.vstack([np.hstack([x,my,S6.mean(0),S9.mean(0)]+list(S6[np.argsort(d)[:4]])),np.hstack(list(S6[np.random.default_rng(0).choice(len(S6),8,replace=False)]))]);Image.fromarray(G.astype(np.uint8)).resize((1120,280),0).save('out/six.png')
