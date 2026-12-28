"""py -X utf8 demo/render.py [--stills] [--en]：逐格畫出 demo/video.html → demo/chinese-digits.mp4（1080x1350、30 fps、無聲；再跑 demo/music.py 加配樂）"""
import sys,json,base64,subprocess,time
from pathlib import Path
R=Path(__file__).parent;sys.path.insert(0,str(R.parent/'src'))
import numpy as np
from synth import strokes,N
from playwright.sync_api import sync_playwright
def mk(c,s):
    S=[np.asarray(p,float) for p in strokes(N[c],np.random.default_rng(s),0)];A=np.vstack(S);a,b=A.min(0),A.max(0);f=72/max(b-a);return [[[round(float(v),2) for v in (q-(a+b)/2)*f+50] for q in p] for p in S]
SIX=[[[round(x/4.4,2),round(y/4.4,2)] for x,y in s] for s in [[[196,62],[214,82],[232,112]],[[70,190],[170,184],[270,178],[372,176]],[[186,234],[166,284],[134,330],[92,366]],[[262,236],[294,272],[326,316],[356,362]]]]   # 和網站開場同一個「六」
EN='--en' in sys.argv;W=R/'work';W.mkdir(exist_ok=True);seeds=[0]*10
with sync_playwright() as pw:
    B=pw.chromium.launch(channel='chrome',headless=True);p=B.new_page()
    for _ in range(20):
        (W/'strokes.js').write_text('const D='+json.dumps([mk(c,seeds[c]+40+c*50) if c!=6 else SIX for c in range(10)]));p.goto((R/'video.html').as_uri()+('?en' if EN else ''));p.evaluate("document.fonts.ready");k=p.evaluate('ok()')
        if all(k):break
        seeds=[s+(not o) for s,o in zip(seeds,k)]
    assert all(k),k;print('十個字都認對；換過筆跡次數',seeds)
    if '--stills' in sys.argv:
        for i,t in enumerate((2.4,4.6,8,12,16.5,20.8,24,29.5)):p.evaluate(f'render({t})');(W/f's{i}.png').write_bytes(base64.b64decode(p.evaluate("c.toDataURL('image/png').split(',')[1]")))
        subprocess.run(['ffmpeg','-y','-v','error','-i',str(W/'s%d.png'),'-vf','scale=480:-1,tile=4x2:padding=8',str(W/'sheet.png')],check=True)
    else:
        o=R/('chinese-digits-en.mp4' if EN else 'chinese-digits.mp4');t0=time.time();f=subprocess.Popen(['ffmpeg','-y','-v','error','-f','image2pipe','-c:v','mjpeg','-r','30','-i','-','-c:v','libx264','-threads','4','-preset','medium','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(o)],stdin=subprocess.PIPE)
        for i in range(31*30):f.stdin.write(base64.b64decode(p.evaluate(f"render({i/30}),c.toDataURL('image/jpeg',.95).split(',')[1]")))
        f.stdin.close();assert f.wait()==0;print(o,o.stat().st_size//1024,'KB',round(time.time()-t0),'秒')
    B.close()
