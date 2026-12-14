# 3D 游戏录制

1. 执行 `pip install -r requirements.txt`。
2. 双击 `Record-3D-Play.bat`，切到游戏窗口，按 **Ctrl+I** 开始录制。切出游戏会暂停，切回来继续录。
3. 再按 **Ctrl+I** 保存，或按 **Win+F10** 保存并退出。

每次录制单独存到 `train-data-storage-folder-3d/` 下。每 300 ms 取一张 JPG 存到 images/，静止窗口未刷新时不补图。16:9 画面最大为 854×480。另存逐帧时间戳、键鼠事件和焦点切换记录。键盘范围为 A–Z、0–9、F1–F12、空格、回车、Tab、Esc、左右 Shift、左右 Ctrl、左右 Alt。鼠标记录左、右、中键、滚轮和相对移动，绝对坐标单独保存。

停止时自动生成 samples.jsonl。每张图对应之后 6 段 100 ms 按键，鼠标相对移动和滚轮按 600 ms 累加。片尾不足 600 ms 的图片保留，不生成标签。
