from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import csv,functools
base=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader(open(base/'results'/f'{name}.csv')))
S=read('summary')[:6]
D=sorted(read('decisive'),key=lambda r:(int(r['keep'])==0,int(r['row'])))
ink='#142c42';muted='#485e74'
img=Image.new('RGB',(1510,1500),'#f5f8fb')
d=ImageDraw.Draw(img)
@functools.lru_cache(None)
def font(n,b):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',n,index=2)
def txt(x,y,s,n=24,col=ink,b=False,a='lm'):
    d.text((x,y),str(s),font=font(n,b),fill=col,anchor=a)
txt(48,58,'PushT   /   改变最终成败的 17 个起点',43,ink,True)
txt(50,120,'1,000 个新起点中有 882 个两条分支均成功，101 个均失败。下表仅列一成一败的配对起点。',26,muted)
colors=[('#fce1dd','#9e3426'),('#cef1e6','#095c4b')]
def cell(x,y,w,h,text,correct):
    bg,fg=colors[int(correct)]
    d.rounded_rectangle((x,y-h/2,x+w,y+h/2),8,bg)
    txt(x+w/2,y,text,23,fg,True,'mm')
cell(50,188,162,48,'选中成功分支',True)
cell(235,188,162,48,'选中失败分支',False)
txt(435,188,'留 = 沿用原计划第五块     重 = 第 21 步重算     ·     数字为成功步，× 为失败',23,muted)
labels=['官方 RH=5','H3 最小','H4 终点','H4 末两步','H5 终点','H5 末两步']
for i,(label,r) in enumerate(zip(labels,S)):
    x=295+194*i
    txt(x+90,260,label,25,ink,True,'mm')
    txt(x+90,304,r['correct']+' / 17',25,muted,True,'mm')
    for j,case in enumerate(D):
        keep=i==0 or case[r['method']]=='keep'
        t=int(case['keep' if keep else 'refresh'])
        cell(x,360+j*55,180,46,('留' if keep else '重')+'   '+(str(t) if t else '×'),bool(t))
for j,case in enumerate(D):
    y=360+j*55
    txt(48,y,case['row'],23,ink,True)
    txt(190,y,'应留' if int(case['keep']) else '应重算',21,muted)
txt(50,277,'数据行',24,ink,True)
d.line((48,551,1460,551),fill='#9eafbf',width=2)
d.line((48,1279,1460,1279),fill='#9eafbf',width=2)
for i,r in enumerate(S):
    x=385+194*i
    txt(x,1320,f"{float(r['sr_pct']):.1f}%",27,ink,True,'mm')
    txt(x,1374,f"{float(r['mean_ms']):.2f} ms",24,ink,True,'mm')
txt(48,1320,'全体闭环成功率',25,ink,True)
txt(48,1374,'每回合平均推理',25,ink,True)
txt(48,1452,'所有组第 26 步统一重新规划。计时使用 RTX 5070 Laptop GPU 单样本回放，含判分与规划，不含仿真和图像预处理。',22,muted)
img.save(base/'decisions.png')
