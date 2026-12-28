"""螢幕手寫的考題：使用者截圖裡的六、我手刻的 10 字、標楷體（三種寬窄）、另一批亂數的合成筆畫"""
import sys;sys.path.insert(0,'src')
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
import synth;from six import x as U,render
if __name__=='__main__':
    X,y,t=[U],[6],['user'];G=json.load(open('src/pad_strokes.json',encoding='utf8'))
    for c in G:X.append(render(G[c]));y.append(synth.N.index(c));t.append('hand')
    F=ImageFont.truetype('C:/Windows/Fonts/kaiu.ttf',300)
    for f in(.75,1,1.3):
        for i,c in enumerate(synth.N):
            im=Image.new('L',(440,440));ImageDraw.Draw(im).text((220,220),c,font=F,fill=255,anchor='mm');X.append(synth.prep.mnistify(np.asarray(im.resize((round(440*f),440)),float)));y.append(i);t.append('kai')
    for c in range(10):
        for i in range(100):X.append(synth.one((c,9*10**6+1000*c+i)));y.append(c);t.append('synth')
    np.savez_compressed('data/padtest.npz',X=np.array(X),y=np.array(y),tag=np.array(t));print(len(X))
