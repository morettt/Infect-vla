"""Download the default models into the local model folder."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from model_files import MODEL_DIR, POLICY_FILENAME, VISION_FILENAME


DOWNLOAD_API = "https://www.modelscope.cn/api/v1/models/morelle/Infect-vla/repo"
DEFAULT_MODELS = {
    POLICY_FILENAME: (111719427, "6701ad89192ad28eb119bac7a3e4097d5f5e6b71ff7668d02f99fbbadd5c20ae"),
    VISION_FILENAME: (346328529, "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9"),
}


def download_model(filename):
    path = MODEL_DIR / filename
    if path.is_file():
        return path

    expected_size, expected_hash = DEFAULT_MODELS[filename]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"正在从魔塔下载 {filename}（{expected_size / 2**20:.0f} MiB）……", flush=True)
    temporary = None
    try:
        with requests.get(DOWNLOAD_API, params={"Revision": "master", "FilePath": filename},
                          stream=True, timeout=(15, 60)) as response:
            response.raise_for_status()
            digest = hashlib.sha256()
            size = 0
            with NamedTemporaryFile(dir=MODEL_DIR, prefix=f".{filename}.", suffix=".part",
                                    delete=False) as output:
                temporary = Path(output.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    size += len(chunk)
                    if size > expected_size:
                        raise ValueError("下载文件超出预期大小")
                    output.write(chunk)
                    digest.update(chunk)
            if size != expected_size or digest.hexdigest() != expected_hash:
                raise ValueError("下载文件校验失败")
        temporary.replace(path)
    except (OSError, ValueError, requests.RequestException) as error:
        raise RuntimeError(f"无法从魔塔下载 {filename}：{error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"已存到 model/{filename}", flush=True)
    return path


if __name__ == "__main__":
    for filename in DEFAULT_MODELS:
        print(download_model(filename))
