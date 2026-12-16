from data import *
from PIL import Image,ImageDraw,ImageFont
import subprocess as sp,functools,sys
ink='#101d32';mut='#b4c5dc';green='#61e6b1';red='#ff9c87';blue='#3684ee';orange='#ed782b';teal='#008464'
notes={
1774503:'RH 4 第 46 步位置仅差 9.91，但角度偏差 25.38°。RH 5 第 47 步两项同时达标。',
94122:'RH 5 第 49 步角度仅差 4.84°，但 T 块仍偏离 41.95。RH 4 第 47 步完成。',
754352:'到第 32 步 T 块姿态完全相同。RH 4 推杆及时到位，RH 5 推杆最接近时仍差 24.76。',
1200684:'RH 5 第 33 步完成。RH 4 随后改变了 T 块姿态，第 45 步 T 块位置仍差 20.10。',
363829:'到第 38 步 T 块姿态完全相同。RH 5 推杆未能靠得足够近，联合位置最小误差为 22.48。',
429182:'RH 4 第 33 步位置和角度均超限。RH 5 第 34 步以 19.50 和 19.19° 同时过关。',
1920109:'第 39 步 T 块姿态才出现差异。RH 4 到第 50 步推杆仍差 20.16，RH 5 第 47 步完成。',
1946720:'RH 4 第 24 步完成。RH 5 第 25 步联合位置误差 20.15，距达标仅差约 0.15。'}
@functools.lru_cache(None)
def font(n,b):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n,index=2)
def txt(x,y,t,n=20,col='white',b=False,anchor='lm'):
 d.text((x,y),str(t),font=font(n,b),fill=col,anchor=anchor)
def dot(x,y,r,c,w=2,fill=None):
 d.ellipse((x-r,y-r,x+r,y+r),fill,outline=c,width=w)
def tee(q):
 a=q[4];c,s=np.cos(a),np.sin(a)
 return [tuple(x) for x in np.array([[-60,0],[60,0],[60,30],[15,30],[15,120],[-15,120],[-15,30],[-60,30]])@np.array([[c,s],[-s,c]])+q[2:4]]
def frame(idx,t):
 global d
 row,seed,p=pairs[idx]
 im=Image.new('RGB',(1440,900),ink);d=ImageDraw.Draw(im)
 txt(35,40,f'PushT    /    {idx+1:02}   of   08',27,green,True)
 txt(370,40,f'数据行  {row}       种子  {seed}',22,mut)
 txt(1400,40,f'第 {t:02} / 50 步',27,'white',True,'rm')
 for j in range(50):
    x=36+j*27.4
    d.rectangle((x,74,x+23,81),green if j<t else '#40516b')
 for j,(st,c,g,e,ok) in enumerate(p):
    h=4+j;x=32+j*700; k=min(t,len(c));q=st[k];color=[blue,orange][j];accent=['#7fbaff','#ffb378'][j]
    status='起点' if not k else f'第 {(k-1)//(h*5)+1} 次规划  ·  第 {(k-1)%(h*5)//5+1} 块'
    if 21<=k<=25:status=['已重规划  ·  第 1 块','沿用初始规划  ·  第 5 块'][j]
    txt(x,119,f'RH = {h}',29,accent,True)
    txt(x+137,119,status,20)
    txt(x+664,119,(f'{k} 步成功' if ok else '50 步未达标') if t>=len(c) else f'执行中  {k:02}',20,(green if ok else red) if t>=len(c) else mut,True,'rm')
    canvas=Image.new('RGB',(512,512),'#f3f6fa');old=d;d=ImageDraw.Draw(canvas)
    for a in range(32,512,32):
        d.line((a,0,a,512),'#e4eaf0');d.line((0,a,512,a),'#e4eaf0')
    d.polygon(tee(g),'#b9ecdc')
    d.polygon(tee(q),'#657892',ink,2)
    d.line(tee(g)+tee(g)[:1],teal,3)
    if k:
        d.line([tuple(v) for v in st[:k+1,:2]],color,4)
        for v in st[:k:5,:2]:dot(*v,4,color,2,'white')
    dot(*q[:2],15,ink,2,color)
    dot(*g[:2],15,teal,3)
    for u,v in (g[:2],g[2:4]):
        d.line((u-7,v,u+7,v),teal,3);d.line((u,v-7,u,v+7),teal,3)
    dot(*q[2:4],4,'white',2,ink)
    if k:
        a=st[k-1,:2];b=a+c[k-1]*100
        d.line((*a,*b),'#bc306b',3);dot(*b,5,'#bc306b',2,'white')
    d=old;im.paste(canvas,(x,152))
    l=x+532
    for m,label in enumerate(['联合位置','角度偏差','推杆误差','T 块误差']):
        y=177+m*107
        txt(l,y,label,19,mut)
        txt(l,y+41,f'{e[k,m]:.2f}'+('°' if m==1 else ''),29,(green if e[k,m]<20 else red) if m<2 else 'white',True)
    txt(l,604,'动作 Δx, Δy',17,mut)
    txt(l,637,('%+.1f %+.1f'%tuple(c[k-1]*100)) if k else '—',17)
    for z in range(10):
        left=x+z*67
        d.rounded_rectangle((left,680,left+62,714),5,color if z*5<k else '#263957')
        txt(left+31,696,('重 ' if z%h==0 else '')+str(z*5+1),16,'white',True,'mm')
 txt(34,751,'绿色轮廓  目标 T 块与推杆',19,green)
 txt(354,751,'蓝 / 橙线  推杆实轨',19,mut)
 txt(605,751,'玫红线  当前指令',19,'#ff96c2')
 txt(849,751,'重  重新规划起始步',19,mut)
 txt(1070,751,'达标  联合位置 < 20 且角度 < 20°',18,green)
 d.rounded_rectangle((30,784,1410,875),14,'#203450')
 line='两侧使用同一初始计划，先执行 4 个动作块。每块 5 步，圆点标出块的起点。' if t<=20 else '第 21 步起，左侧根据新观测重新规划，右侧继续执行原计划。右侧第 26 步才重新规划。'
 if t>=26:line='两侧已进入不同的反馈周期。联合位置误差 = √(推杆位置误差² + T 块位置误差²)，成功后该侧画面冻结。'
 if t>=min(len(v[1]) for v in p):line=notes[row]
 txt(720,828,line,22,'white',True,'mm')
 return im
def render(i):
 row,seed,p=pairs[i]
 name=f'{i+1:02}-{row}.mp4'
 proc=sp.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1440x900 -r 10 -i - -an -c:v libx264 -threads 3 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart {name}'.split(),stdin=sp.PIPE)
 for t in range(51):
    im=frame(i,t)
    if t==min(len(v[1]) for v in p):im.save(name[:-4]+'.png')
    proc.stdin.write(im.tobytes()*(30 if t==50 else 10 if t in (0,20,25) else 2 if t<20 else 4))
 proc.stdin.close();assert proc.wait()==0
 print(name,flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:frame(7,24).save('preview.png')
 else:
    from multiprocessing import Pool
    with Pool(4) as pool:pool.map(render,range(8))
