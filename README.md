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
- `Record-Human-Play.bat`：真人试玩录制。装好 Node.js 后双击，进入游戏按方向键开始录制，每 300 ms 截一张 Windows 屏幕图，将截图、三段按键和局日志保存到 `train-data-storage-folder-new/`。
- `Record-3D-Play.bat`：录制白名单游戏窗口和键鼠，默认只录 sekiro.exe。操作见 [3D 录制](recording3d/README.md)。
