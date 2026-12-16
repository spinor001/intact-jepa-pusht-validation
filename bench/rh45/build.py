from render import pairs,notes,base,csv,np,sp
import os
os.chdir(base)
with open('steps.csv','w',newline='') as f,open('analysis.md','w') as md,open('list.txt','w') as li,open('chapters.txt','w') as meta:
 w=csv.writer(f)
 w.writerow('row seed rh step success agent_x agent_y block_x block_y angle_rad goal_agent_x goal_agent_y goal_block_x goal_block_y goal_angle_rad dx dy joint_error angle_deg agent_error block_error'.split())
 print(';FFMETADATA1',file=meta)
 print('''# RH 4 与 RH 5 的 8 个翻转回合

[合辑](RH4-vs-RH5.mp4) · [逐步数据](steps.csv)

左侧 RH 4，右侧 RH 5。视频使用仿真状态和 T 块几何重绘，时间轴按步同步，关键步慢放。绿色标记为目标，实线为推杆路径，玫红指令线从上一步推杆位置出发，位移为原始动作乘 100。成功后冻结，不计后续状态。

前 20 步的指令、状态逐项相同。第 21 步 RH 4 根据新观测更新计划，RH 5 继续执行原计划第 5 块。之后 RH 5 在第 26 步切换，RH 4 在第 41 步再次切换。除第 8 例的首次过关发生于第 24 步外，其他成功都发生在第 26 步以后，不能把所有差异单独归因于第五块。

联合位置误差为推杆和 T 块位置误差的平方和开根号。它与环形角度误差必须在同一步分别小于 20 和 20°。表内位移采用 512 × 512 仿真坐标。第 21 步指令差是两侧目标位移之差的模。

| 视频 / 行号 | 种子 | 达标侧 / 步 | 第 21 步指令差 | 轨迹证据 |
|---|---:|---|---:|---|''',file=md)
 for i,(row,s,p) in enumerate(pairs):
    name=f'{i+1:02}-{row}.mp4'
    assert float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',name]))==21
    print(f"file '{name}'",file=li)
    print(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={i*21000}\nEND={(i+1)*21000}\ntitle={i+1:02} PushT {row}',file=meta)
    assert not np.array_equal(p[0][1][20],p[1][1][20])
    for h,(st,c,g,e,ok) in enumerate(p,4):
        if ok:win=f'RH {h} / {len(c)}'
        for t,q in enumerate(st):
            w.writerow([row,s,h,t,int(ok and t==len(c)),*q[:5],*g[:5],*(c[t-1]*100 if t else ['','']),*e[t]])
    print(f'| [{row}]({name}) | {s} | {win} | {np.linalg.norm(p[0][1][20]-p[1][1][20])*100:.2f} | {notes[row]} |',file=md)
 print('\n建议使用相同的 300 个起点做一次受控实验。只更换第 21～25 步指令来源，从第 26 步起两侧采用相同的重规划时刻，各自使用真实观测和历史动作，再统计成败翻转。这样能区分首次选择和后续重规划节奏的影响。',file=md)
sp.run('ffmpeg -v error -y -f concat -safe 0 -i list.txt -i chapters.txt -map 0:v -map_chapters 1 -c copy -movflags +faststart RH4-vs-RH5.mp4'.split(),check=True)
