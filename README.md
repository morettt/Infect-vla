# Windows 部署

在项目目录打开 Anaconda Prompt，执行：

```bat
conda create -n infect-vla python=3.11 -y
conda activate infect-vla
```

按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择适合本机的版本，单独安装 `torch` 和 `torchvision`。

然后安装项目依赖并启动游戏。

```bat
pip install -r requirements.txt
python download_models.py
Play-Model-Browser.bat
```

`download_models.py` 将权重下载到 `model/`，已有文件会跳过。
