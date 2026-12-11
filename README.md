# Windows 部署

在项目目录打开 Anaconda Prompt，执行：

```bat
conda create -n infect-vla python=3.11 -y
conda activate infect-vla
pip install -r requirements.txt
```

在同一个窗口启动。首次运行自动从魔塔下载权重到 `model/`：

```bat
Play-Model-Browser.bat
```
