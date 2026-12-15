# 从 PPO 到 DT600

在项目根目录按主 README 安装依赖，再运行 `pip install -r fine-tuning/requirements.txt`。V2 和 V3 训练需要 CUDA，两个阶段的 ViT 缓存合计约 228 GiB。

## V1 · 训练 PPO 老师并采集数据

使用下方魔搭数据包可跳过这一步。自行采集需要 Node.js 和 Chrome 或 Edge，先确保 `fine-tuning/train-data/` 下没有同名数据目录。

```bash
python fine-tuning/ppo/train.py
python fine-tuning/ppo/collect.py
```

PPO 每 100 ms 根据可见游戏状态选择按键，按 36 局验证均分保存 `fine-tuning/ppo/output/best.zip`。采集脚本用该权重生成两批图像和动作标签，排除原验证及盲测地图。

参数在 `ppo/config.yaml`。默认从零训练。历史 85.90 分的老师从已有 700 万步权重继续训练，该起点未随仓库发布。如已有该权重，可用 `python fine-tuning/ppo/train.py --resume 路径/best.zip` 替代第一条命令。从零训练的成绩和生成的数据会有差异。

### V1 提升实验

运行 `python fine-tuning/ppo/train.py --target90` 从零训练。参数见 `ppo/config.yaml` 的 `target90`，每约 25 万步验证 36 局，连续三次均分达到 90 或用完 1,600 万步预算后停止。

训练时有 20% 的机会重试失败的训练图，每张最多额外练一次。模型加入前 100 和 200 ms 的玩家与最近四个实体的状态，奖励无伤过障。验证时不重试。新旧模型输入维度不同，请勿混用续训权重。

采集时用 `python fine-tuning/ppo/collect.py --teacher fine-tuning/ppo/output90/best.zip`。请先确认训练数据目录内没有同名目录。

## V2 · 训练基础视觉策略

下载 [第一批 round0_train_100k.zip](https://www.modelscope.cn/api/v1/models/morelle/Infect-vla/repo?Revision=master&FilePath=fine-tuning%2Fround0_train_100k.zip)，将包内两个目录解压到 `fine-tuning/train-data/`。自行采集过则跳过下载。

```bash
python fine-tuning/train_round0.py --check-data
python fine-tuning/train_round0.py
```

第一批共 102,802 张图、100,026 个五图窗口。冻结 ViT，随机初始化策略，每 300 ms 一张图，预测 3 段各 100 ms 的动作。按 `round0.yaml` 训练 8 轮，每轮保存 EMA。新版 V3 默认使用第 7 轮的 `fine-tuning/round0-output/ema_7.pt`。

每轮保存 EMA 后自动跑 36 局评测，温度 0.55、0 ms 延迟。也可以用 `python benchmark/eval_round0.py fine-tuning/round0-output/ema_1.pt` 单独评测指定轮次，或用 `python benchmark/eval_round0.py` 为此前已启动的训练逐轮补测。

## V3 · 延迟适配

下载 [第二批 dt600_train_100k.zip](https://www.modelscope.cn/api/v1/models/morelle/Infect-vla/repo?Revision=master&FilePath=fine-tuning%2Fdt600_train_100k.zip)，将包内两个目录解压到同一位置。自行采集过则跳过下载。

```bash
python fine-tuning/train_dt600.py --check-data
python fine-tuning/train_dt600.py
```

新训练优先读取 V2 第 7 轮权重，缺失时依次查找第 6 轮和 `fine-tuning/initial/round0_ema_6.pt`。续训沿用原实验的起始权重。第二批共 100,000 张图、93,417 个窗口，按 100–600 ms 随机间隔抽取 5 张图，加入时间差和实际历史按键，预测 6 段各 100 ms 的动作。

参数在 `config.yaml`，默认训练 8 轮，发布版对应 `fine-tuning/output/ema_7.pt`。两阶段均可重跑原命令从上一个完整轮次恢复。

## 只狼 3D 行为克隆 V1

在项目根目录执行以下命令。需要本地 ViT 权重和训练脚本中指定的十局录制。

```bat
conda activate infect-vla
python fine-tuning/train_sekiro.py --smoke
python -u fine-tuning/train_sekiro.py
```

前八局训练，末两局验证。每个清洗段按帧号连续取五张图，步长一帧。标签取最后一帧之后六步。冻结 ViT-B/16，每帧缓存 CLS 和 4×4 空间特征。三层 Transformer 用六个查询分别输出十键及两轴分桶。总损失为加权按键 BCE 加两轴交叉熵均值。验证时按键阈值为 0.5，鼠标按最高概率桶中心与未截断的真实值计算 MAE。

输出目录为 `fine-tuning/sekiro-v1-output/`。每轮保存 `ema_k.pt`、`latest_checkpoint.pt` 和 `history.json`。中断后重新运行正式命令可复用缓存并从最近完整轮次恢复。单批检查不写入训练断点。
