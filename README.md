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

## BAT 用途

- `Play-Model-Browser.bat`：打开游戏，让模型用浏览器里的游戏画面试玩。
- `Play-Model.bat`：打开游戏，让模型用 Windows 显示器截图试玩。
- `Play-Benchmark-Map.bat`：用浏览器取图，在前台跑 6 张固定地图，可看模型游玩和分数。
- `Play-Benchmark-Map-Screen.bat`：用 Windows 显示器截图，在前台跑同样的 6 张地图，可看模型游玩和分数。
- `Benchmark-36.bat`：在后台跑 36 局固定评测，输出成绩。

## 云服务器试玩

将公网 HTTPS 地址转发至服务器端口 6006 后，在服务器运行：

```bash
python play_model_browser.py
```

用自己的浏览器打开平台提供的公网 HTTPS 地址。
