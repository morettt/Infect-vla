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

- `Play-Sekiro.bat`：启动只狼 V1 推理，默认暂停。需本机安装 Conda、项目 ViT 权重和 `fine-tuning/sekiro-v1-output/ema_8.pt`。等终端显示 就绪，切入游戏手动锁定后按 Tab+O 接管，再按 Tab+O 暂停，F10 退出。等待时再按 Tab+O 可取消。游戏前台稳定 1 秒后开始采集，等待上限 10 秒。提示音中音表示等待，高音表示接管，低音表示暂停。失焦会松键并暂停。配置见 `play/sekiro_live.json`。默认禁用中键。鼠标 argmax 在第 9、10 局验证时始终预测零位移，可选 mean 进行实验。终端耗时单位为毫秒，P50/P95 统计最近 100 次推理，frame-to-plan 包含采集等待。

- `Play-Model-Browser.bat`：打开游戏，让模型用浏览器里的游戏画面试玩。
- `Play-Model.bat`：打开游戏，让模型用 Windows 显示器截图试玩。
- `Play-Benchmark-Map.bat`：用浏览器取图，在前台跑 6 张固定地图，可看模型游玩和分数。
- `Play-Benchmark-Map-Screen.bat`：用 Windows 显示器截图，在前台跑同样的 6 张地图，可看模型游玩和分数。
- `Benchmark-36.bat`：在后台跑 36 局固定评测，输出成绩。
- `Record-Human-Play.bat`：真人试玩录制。装好 Node.js 后双击，进入游戏按方向键开始录制，每 300 ms 截一张 Windows 屏幕图，将截图、三段按键和局日志保存到 `train-data-storage-folder-new/`。
- `Record-3D-Play.bat`：录制白名单游戏窗口和键鼠，默认只录 sekiro.exe。操作见 [3D 录制](recording3d/README.md)。
