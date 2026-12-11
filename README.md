# Windows 部署

在项目目录打开 Anaconda Prompt，执行：

```bat
conda create -n infect-vla python=3.11 -y
conda activate infect-vla
pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python download_models.py
Play-Model-Browser.bat
```

`download_models.py` 使用魔搭官方 SDK 将权重下载到 `model/`，已有文件会跳过。

## 云服务器试玩

将公网 HTTPS 地址转发至服务器端口 6006 后，在服务器运行：

```bash
python play_model_browser.py --public-url https://你的公网域名:8443
```

用自己的浏览器打开同一个公网地址。
