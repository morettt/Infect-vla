# 3D 游戏录制

1. 执行 `pip install -r requirements.txt`。
2. 双击 `Record-3D-Play.bat`，切到游戏窗口后按住 **Tab** 再按 **I** 开始，再按一次组合键保存。默认只允许 sekiro.exe。录制时游戏所在显示器显示 5 像素红框。游戏仍会收到按键。
3. 切出游戏时暂停画面与键鼠记录，切回原窗口持续 1 秒后自动开新段。**Win+F8** 手动暂停或继续，手动暂停后切回不会自动继续。
4. **Win+F9** 直接删除当前未保存的整次录制（包括暂停前各段）。**Win+F10** 保存并退出。

可用 `Record-3D-Play.bat --interval-ms 100 --allow-process sekiro.exe` 指定采集间隔和进程名。重复传入 `--allow-process` 可指定多个进程，替换默认名单。

录制时以首张至少 320×180 的画面尺寸为准，尺寸变化时跳过并记录断点。改变游戏分辨率后请重新开录。保存时自动过滤异常尺寸、近黑和近白画面（灰度均值小于 5 或大于 250，且标准差小于 5），并过滤 Alt、Tab、Win 和录制快捷键。标签的 `segment` 为清洗后分段，`source_segment` 为原始段号。

对已有 JPG 录制执行 `python recording3d/export.py 录制目录` 会重新生成并替换该目录的 samples.jsonl，保留原图和原始事件。

每次录制单独存到 `train-data-storage-folder-3d/` 下。默认每 100 ms 最多取一张 JPG 存到 images/，静止窗口未刷新时不补图。最大 854×480，质量 90。另存逐帧时间戳、键鼠事件和录制时间范围。键盘范围为 A–Z、0–9、F1–F12、空格、回车、Tab、Esc、左右 Shift、左右 Ctrl、左右 Alt。鼠标记录左、右、中键、滚轮和相对移动，绝对坐标单独保存。

停止时自动生成 samples.jsonl。每张图对应之后 6 段各 100 ms 的动作。`keys[i]`、`mouse_deltas[i]`（相对位移之和 [dx, dy]）、`wheels[i]`（滚轮增量之和）对应同一段。每段录制末尾不足 600 ms 的图片保留，不生成跨段标签。丢帧数仅统计写盘队列满时丢弃的帧。
