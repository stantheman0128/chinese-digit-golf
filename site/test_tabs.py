"""py -X utf8 site/test_tabs.py：用無頭 Chrome 測多分頁、斷線重送、刪除（暫存資料庫，要有 playwright）"""
import sys,tempfile,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import server,export
from playwright.sync_api import sync_playwright
server.H.log_message=lambda *a:None
YI=[[80,220],[360,218]];ER=[[[140,140],[300,140]],[[90,320],[360,315]]]
def write(p,S):
    p.bring_to_front();p.locator('#pad').scroll_into_view_if_needed();b=p.locator('#pad').bounding_box();k=b['width']/440
    for t in S:
        p.mouse.move(b['x']+t[0][0]*k,b['y']+t[0][1]*k);p.mouse.down();[p.mouse.move(b['x']+x*k,b['y']+y*k,steps=4) for x,y in t[1:]];p.mouse.up()
def msg(p):p.wait_for_timeout(1000);return p.inner_text('#msg')
# 加上兩個參數可改測正式版程式：網址、本機 D1 的 sqlite 檔
EXT=sys.argv[1:3]
with tempfile.TemporaryDirectory() as t,sync_playwright() as pw:
    if EXT:U,db=EXT
    else:db=Path(t)/'t.db';v=server.serve(0,db);U=f'http://127.0.0.1:{v.server_address[1]}/';threading.Thread(target=v.serve_forever,daemon=True).start()
    R=lambda:export.rows(db,'train')+export.rows(db,'exam');B=pw.chromium.launch(channel='chrome',headless=True)
    def ctx():
        c=B.new_context();c.on('page',lambda p:p.on('dialog',lambda d:d.accept()));return c
    c=ctx();a,b=c.new_page(),c.new_page();a.goto(U);b.goto(U if EXT else U.replace('127.0.0.1','localhost'));assert b.url==U,b.url
    OFF=lambda p:'已關閉' in p.inner_text('#note');assert not OFF(a);a.click('#opt');b.wait_for_timeout(200);assert OFF(a) and OFF(b);write(b,[YI]);b.click('#digits .guess');assert '沒有儲存' in msg(b) and R()==[];a.bring_to_front();a.click('#opt');b.wait_for_timeout(200);assert not OFF(b);print('按「我不願意」：兩分頁都停止儲存')
    write(a,[YI]);write(b,[YI]);a.evaluate("document.querySelector('#digits .guess').click()");b.evaluate("document.querySelector('#digits .guess').click()");msg(a);msg(b)
    r=R();assert len(r)==2 and len({x['writer'] for x in r})==1,r;print('兩分頁同時存：同一編號')
    write(b,[YI]);a.bring_to_front();a.click('#data summary');a.click('#forget');a.wait_for_timeout(300);assert R()==[] and '2 個字' in a.inner_text('#fmsg');assert OFF(b)
    b.bring_to_front();b.click('#digits .guess');assert '沒有儲存' in msg(b) and R()==[];print('一個分頁刪除後，另一個不再儲存')
    a.close();b.click('#opt')
    def lose(route):
        route.fetch();route.abort()          # 伺服器收到了，但回應遺失
    write(b,[YI]);b.route('**/api/digits',lose);b.click('#digits .guess');assert '沒有存成功' in msg(b) and len(R())==1;b.unroute('**/api/digits')
    b.click('#digits button[data-i="7"]');assert '已儲存' in msg(b);r=R();assert len(r)==1 and (r[0]['label'],r[0]['answer'])==(7,1),r;print('回應遺失後改答案：存的是新答案')
    write(b,[YI]);b.route('**/api/digits',lose);b.click('#digits .guess');msg(b);assert len(R())==2;b.unroute('**/api/digits');b.click('#clear');msg(b);assert len(R())==1;print('回應遺失後按「清空」：那一筆有清掉')
    write(b,[YI]);b.route('**/api/digits',lose);b.click('#digits .guess');msg(b);b.unroute('**/api/digits');write(b,[[[90,320],[360,315]]]);b.click('#digits .guess');msg(b);r=R();assert len(r)==2 and len(r[-1]['strokes'])==2 or len(r[0]['strokes'])==2,r;print('回應遺失後補一筆：存的是新筆畫')
    n=len(R());write(b,[YI]);b.route('**/api/digits',lose);b.click('#digits .guess');msg(b);assert len(R())==n+1;b.unroute('**/api/digits');b.click('#opt');msg(b);assert len(R())==n;b.click('#opt');print('回應遺失後按「我不願意」：那一筆有撤回')
    write(b,[YI]);b.route('**/api/digits',lose);b.click('#digits .guess');msg(b);assert len(R())==n+1;b.unroute('**/api/digits');b.route('**/api/digits',lambda r:r.fulfill(status=429,json={'error':'x'}) if r.request.post_data_json['op']=='save' else r.continue_());b.click('#digits .guess');assert '沒有儲存' in msg(b) and len(R())==n;b.unroute('**/api/digits');print('回應遺失後遇到次數上限：那一筆有撤回')
    c2=ctx();c2.add_init_script("Object.defineProperty(window,'localStorage',{get(){throw Error()}})");d=c2.new_page();E=[];d.on('pageerror',lambda e:E.append(str(e)));d.goto(U);assert d.is_hidden('#opt');n=len(R());write(d,[YI]);d.click('#digits .guess');assert '沒有儲存' in msg(d) and len(R())==n and not E;print('不能保存編號的瀏覽器：可玩、不存')
    e=ctx().new_page();e.goto(U);assert e.inner_text('#ans')=='六' and e.is_disabled('#digits button >> nth=6') and e.is_disabled('#undo');n=len(R());write(e,[YI]);assert e.inner_text('#ans')=='一';e.click('#digits .guess');msg(e);assert e.inner_text('#ans')=='一' and len(R())==n+1;e.click('#digits button >> nth=7');assert '已更改' in msg(e);r=R();assert len(r)==n+1 and sum((x['label'],x['answer'])==(7,1) for x in r)==2;print('點錯再選一次：同一筆改成新答案');r=sorted(map(str,R()));e.click('#opt');e.click('#digits button >> nth=2');assert '沒有更改' in msg(e) and sorted(map(str,R()))==r;e.click('#opt');print('開場示範「六」不會被存；回饋後字留在畫面上');write(e,ER);q=e.locator('#bars em').all_inner_texts();assert len(q)==10 and e.locator('#bars .on span').inner_text()==e.inner_text('#ans');e.click('#undo');assert e.inner_text('#ans')=='一';e.click('#undo');assert e.inner_text('#bars em')=='';assert sum(int(x[:-1]) for x in q)==100 and len(set(q))>5;print('占比',q,'；上一步正常')
    import sqlite3
    def C():
        k=sqlite3.connect(db);r=dict(k.execute('SELECT what,SUM(n) FROM counts GROUP BY what'));k.close();return[r.get(w,0) for w in('open','write','tap')]
    o=C();p=ctx().new_page();p.goto(U);write(p,ER);p.click('#digits .guess');msg(p);p.click('#digits button >> nth=7');msg(p);assert[x-y for x,y in zip(C(),o)]==[1,1,1],(o,C())
    p.click('#opt');write(p,[YI]);p.click('#digits .guess');msg(p);p.reload();p.wait_for_timeout(500);assert[x-y for x,y in zip(C(),o)]==[1,1,1];print('每日計數：開啟、寫字、點答案各一次；改答案不重複數，關閉後不計')
    B.close()
    if not EXT:v.shutdown();v.server_close()
    print('全部通過')
