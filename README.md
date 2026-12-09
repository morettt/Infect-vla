# Infect-vla

研究 game VLA 的泛化。这里包含 Mossbound 游戏、五图 Δt / 六段动作模型的本地推理，以及固定种子的 36 局评测。

## Windows 本地试玩

1. 安装 64 位 Python。从 PyTorch 官网安装与你显卡匹配的 `torch` 和 `torchvision`，然后在仓库目录执行 `python -m pip install -r requirements.txt`。单显示器可额外安装 `dxcam` 来启用 DXGI 快速截图。
2. 把兼容的 **Δt + 600 ms EMA 权重**放进仓库根目录的 `model/`，例如 `model/ema_7.pt`。目录里只有一个策略权重时会自动加载。保留多个版本时，把想用的权重命名为 `model.pt`，或把该文件拖到 `Play-Model.bat` 上。
3. 双击 `Play-Model.bat`。保持游戏窗口在主屏前台，建议最大化，按 **F8** 开关模型。自动选择 CUDA 或 CPU。也可以直接打开 `dist/index.html` 手玩。

冻结的图像编码器可放在 `model/vit_b_16-c867db91.pth`。如果未放入，Torchvision 会使用本机缓存或在首次运行时下载。两个文件都在时，试玩可以离线运行。Git 会忽略本地权重。

试玩把主屏截图按比例缩到最长边 640 像素，再由模型统一转成 448×448。2K 和 3.2K 都会自动转换。Windows 显示缩放、浏览器缩放、宽高比和窗口占比会影响画面布局，建议保持浏览器 100% 缩放及相同窗口布局。

## 36 局评测

安装 Chrome 或 Edge，双击 `Benchmark-36.bat`。默认跑 0 ms、40 ms、200 ms、随机 150–250 ms 加截图抖动四档。每档重用同一组 36 个地图和采样种子。浏览器固定为 640×400、DPR 1。延迟由游戏时钟模拟。

```powershell
python benchmark/eval_dt600.py --cases 200 jitter
```

另外支持 `local_jitter`（20–120 ms＋截图抖动）、`latency_jitter`（仅延迟抖动）和 `capture_jitter`（仅截图抖动）。逐局成绩和汇总写到 `benchmark-results/`。同一权重重新启动时会接着跑剩余局数，换权重时请另选 `--output` 目录。不同 GPU、CPU 和浏览器版本可能影响分数。
