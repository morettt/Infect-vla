# 复现 DT600

1. 下载 [dt600_train_100k.zip](https://www.modelscope.cn/api/v1/models/morelle/Infect-vla/repo?Revision=master&FilePath=fine-tuning%2Fdt600_train_100k.zip)，解压到这里的 `train-data/`。它包含两批共 100,000 张 JPEG 及各自的动作清单。ZIP 的 SHA-256 为 `22519cd20dbca53f57d974340fd67058208f37ccc778ab379cfd024b98a8ad46`。
2. 将原始 Round 0 第 6 轮 EMA 放到 `initial/round0_ema_6.pt`。云端原件在 `/root/autodl-fs/mossbound_round0_reaction100_visual_100k/ema_6.pt`。
3. 在 CUDA 环境执行 `pip install -r fine-tuning/requirements.txt`，然后运行 `python fine-tuning/train_dt600.py`。输出在 `fine-tuning/output/`，项目发布版对应 `ema_7.pt`。

训练默认读取 `config.yaml`，其他配置文件可通过 `--config` 指定。`original_config.json` 是原版训练的配置记录。云端训练脚本所用的 vla 环境当前为 Python 3.10、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、Pillow 12.3.0。冻结 ViT 特征缓存需要约 112 GiB 的磁盘空间；已完成的缓存和断点可在下次训练时复用。

运行 `python fine-tuning/train_dt600.py --check-data` 可以只核对数据清单和五帧样本结构。
