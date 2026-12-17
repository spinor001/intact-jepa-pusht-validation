from pathlib import Path
import csv
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
base=Path(__file__).resolve().parent
data=list(csv.DictReader(open(base/'results/focus.csv')))
img=Image.new('RGB',(1680,970),'#f6f8fb')
d=ImageDraw.Draw(img)
ink='#112a42';mute='#475e76'
colors=[('#c7f2df','#075e45'),('#ffddd6','#932e21'),('#dde9f6','#254b77'),('#e6e9ee','#565f6c')]
@lru_cache(None)
def font(size,b):
 return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size,index=2)
def label(x,y,t,size=23,c=ink,b=False,anchor='lm'):
 d.text((x,y),str(t),font=font(size,b),fill=c,anchor=anchor)
label(54,55,'PushT   /   八个回合的分支选择与闭环结果',36,ink,True)
label(54,112,'格内为第 21 步的选择和首次成功步。留 = 沿用第五块，重 = 重新规划，× = 50 步内未成功。',23,mute)
for x,t,(bg,fg) in zip([54,440,830,1220],['仅选中分支成功','仅另一分支成功','两条分支都成功','两条分支都失败'],colors):
 d.rounded_rectangle((x,154,x+34,184),6,bg);label(x+50,168,t,22,fg,True)
rows=['429182','1774503','1200684','363829','1946720','94122','754352','1920109']
for i,row in enumerate(rows):
 y=334+i*70
 label(50,y,row,26,ink,i<2)
for x,p,title in [(212,25,'主实验   /   第 26 步规划后执行到底'),(936,5,'密集反馈   /   第 26 步起每 5 步规划')]:
 label(x,235,title,26,ink,True)
 for h in range(1,6):
    left=x+(h-1)*140
    label(left+65,278,f'H = {h}',21,mute,True,'mm')
    for i,row in enumerate(rows):
        y=334+i*70
        r,=[a for a in data if a['row']==row and int(a['period'])==p and int(a['h'])==h]
        k,b,ok=(int(r[key])>0 for key in ['k','r','actual'])
        bg,fg=colors[(2 if k else 3) if k==b else (0 if ok else 1)]
        d.rounded_rectangle((left,y-30,left+130,y+30),9,bg)
        label(left+65,y,('留' if r['choice']=='keep' else '重')+'  '+(r['actual'] if ok else '×'),25,fg,True,'mm')
label(52,933,'H 为预测的动作块数，每块 5 步。两种反馈节奏共享同一个选支结果，颜色按各自的配对仿真结果标注。',21,mute)
img.save(base/'decisions.png')
