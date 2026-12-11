# Windows 部署

在项目目录打开 Anaconda Prompt，执行：

```bat
conda create -n infect-vla python=3.11 -y
conda activate infect-vla
pip install -r requirements.txt
python download_models.py
Play-Model-Browser.bat
```

`download_models.py` 将权重下载到 `model/`，已有文件会跳过。
