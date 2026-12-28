"""py -X utf8 site/font.py：從本機 Noto Sans TC（SIL OFL 1.1）切出頁面用到的字 → site/font.woff2。改過頁面文字要重跑。"""
from pathlib import Path
from fontTools import subset
D=Path(__file__).parent;t=''.join(sorted({c for c in (D/'index.html').read_text(encoding='utf8') if c>' '}|{chr(i) for i in range(32,127)}))
o=subset.Options();o.flavor='woff2';o.layout_features=['*'];o.name_IDs=['*'];f=subset.load_font('C:/Windows/Fonts/NotoSansTC-VF.ttf',o);s=subset.Subsetter(o);s.populate(text=t);s.subset(f);subset.save_font(f,str(D/'font.woff2'),o);print(len(t),'字',(D/'font.woff2').stat().st_size//1024,'KB')
