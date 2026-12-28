"""py -X utf8 site/og.py：截分享縮圖 → site/og.png（1200x630）"""
import sys,tempfile,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent));import server
from playwright.sync_api import sync_playwright
server.H.log_message=lambda *a:None
with tempfile.TemporaryDirectory() as t,sync_playwright() as pw:
    v=server.serve(0,Path(t)/'x.db');threading.Thread(target=v.serve_forever,daemon=True).start();b=pw.chromium.launch(channel='chrome');p=b.new_page(viewport=dict(width=1200,height=630),bypass_csp=True);p.goto(f'http://127.0.0.1:{v.server_address[1]}/')
    p.add_style_tag(content='.hero{height:630px;padding:86px 0!important}#fb,.save,#ask,#undo,#clear{display:none!important}');p.evaluate('document.fonts.ready');p.wait_for_timeout(300);p.screenshot(path=str(Path(__file__).parent/'og.png'));b.close();v.shutdown();v.server_close()
