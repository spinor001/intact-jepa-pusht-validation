# INTACT-JEPA · PushT 原版闭环验证

使用 [zju3dv/INTACT-JEPA 的固定提交](https://github.com/zju3dv/INTACT-JEPA/tree/f0907464299f29a19844fdcae835f8a47749e5d9) 和单任务 E1 PushT 权重。仅使用上游原版 Direct 推理。这里的结果仅覆盖本次 PushT 起点和协议。

[完整复验报告](bench/rh15/recheck-20261216-213931/REPORT.md) · [八例逐步分析](bench/rh45/analysis.md) · [视频合辑](bench/rh45/RH4-vs-RH5.mp4) · [逐步误差 CSV](bench/rh45/steps.csv)

种子 0、1、42 各 100 个起点。目标为起点后 25 步，预算 50 步。每次生成 5 块，每块 5 步，执行 RH 块后重新规划。仿真用真实历史动作，首个满足联合位置误差 < 20 且角度误差 < 20° 的步算成功。

| RH | 成功 | 成功率 | 单次中位数 ms | 每回合累计均值 ms |
|---:|---:|---:|---:|---:|
| 1 | 268/300 | 89.33% | 24.87 | 130.77 |
| 2 | 264/300 | 88.00% | 25.38 | 83.29 |
| 3 | 262/300 | 87.33% | 24.07 | 53.59 |
| 4 | 259/300 | 86.33% | 25.44 | 47.12 |
| 5 | 259/300 | 86.33% | 24.19 | 31.15 |

在 RTX 5070 Laptop GPU 上批量闭环评测，单独回放 4,073 次单样本规划，耗时不含仿真和图像预处理。种子 42 的 RH 2 中位数达到 38.18 ms，保留该波动。最后一组从断点续跑。两次原版实验共对照 1,500 对回合，状态、动作和成功步一致。跨硬件可能无法逐元素复现。

## 离线核验

仅需 Python 和 NumPy。以下命令从已保存轨迹重新判分，并比较两轮结果。运行时请保持 Python 断言开启。

```bash
python -m pip install numpy==2.2.6
python bench/rh15/metrics.py recheck-20261216-213931
python bench/rh15/recheck-20261216-213931/verify_repeat.py
```

视频重建还需 Pillow、FFmpeg、ffprobe 和 Ubuntu fonts-noto-cjk。进入 bench/rh45，依次执行 `python render.py` 和 `python build.py`。

## 重跑 GPU 评测

使用 Linux、Python 3.12、CUDA 12.8 对应的 PyTorch 2.8.0，以及 curl、zstd 和 Git。仓库不含模型、上游源码和训练集。遵守[模型](https://huggingface.co/INTACT-JEPA/INTACT/tree/main/INTACT)与[数据集](https://huggingface.co/datasets/quentinll/lewm-pusht)的使用条件。下载和解压数据建议预留至少 70 GB。

```bash
unset PYTHONPATH ONLY_RH ONLY_SEED
git clone https://github.com/zju3dv/INTACT-JEPA.git
git -C INTACT-JEPA checkout --detach f0907464299f29a19844fdcae835f8a47749e5d9
python3.12 -m venv env
env/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
env/bin/python -m pip install --no-deps -r bench/requirements.lock
curl -fL https://huggingface.co/INTACT-JEPA/INTACT/resolve/main/INTACT/intact-goal-e1-single-seed3072.tar.gz -o seed3072.tar.gz
tar xzf seed3072.tar.gz checkpoints/intact_goal_pusht_s3072_p77_v1/weights_epoch_1.pt
env/bin/python bench/fetch_data.py
env/bin/python -c "import h5py,hdf5plugin,numpy as np; f=h5py.File('bench/data/pusht_expert_train.h5','r'); np.save('pusht_frames.npy',f['pixels'][[0,25]])"
./verify.sh
./bench/run.sh repeat
./bench/rh15/finish.sh repeat
```

已有数据可直接放到 `bench/data/pusht_expert_train.h5` 并跳过数据下载。校验脚本检查权重、上游 jepa.py、两张示例帧和单次 CUDA 输出。新实验写到 bench/rh15/repeat，自动跳过已完成的组。使用新目录名可重新运行。原版参考文件在 bench/rh15/results，请保留。
