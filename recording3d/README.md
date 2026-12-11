# 3D 游戏录制

1. 执行 `pip install -r requirements.txt`。
2. 双击 `Record-3D-Play.bat`，切到游戏窗口，按 **Win+F9** 开始录制。切出游戏会暂停，切回来继续录。
3. 再按 **Win+F9** 保存，或按 **Win+F10** 保存并退出。

每次录制单独存到 `train-data-storage-folder-3d/` 下。默认录 480p H.264 视频，目标 60 FPS。16:9 画面最大为 854×480。另存逐帧时间戳、键鼠事件和焦点切换记录。键盘范围为 A–Z、0–9、F1–F12、空格、回车、Tab、Esc、左右 Shift、左右 Ctrl、左右 Alt。鼠标记录左、右、中键、滚轮和相对移动，绝对坐标单独保存。

导出训练样本时运行 `python recording3d/export.py 录制目录`。默认每 300 ms 取图，将之后 600 ms 的键盘和鼠标按键状态切成 6 段，每段 100 ms，鼠标相对移动和滚轮在整块内累加。原始事件留在录制目录，训练标签不会跨切出游戏的间隔。

截图间隔和动作覆盖时长可分别用 `--interval-ms` 和 `--action-ms` 调整。
