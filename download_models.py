"""Download the default models into the local model folder."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from modelscope.hub.file_download import model_file_download

from core.model_files import MODEL_DIR, POLICY_FILENAME, VISION_FILENAME


MODEL_ID = "morelle/Infect-vla"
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
    print(f"正在从魔搭下载 {filename}（{expected_size / 2**20:.0f} MiB）……", flush=True)
    with TemporaryDirectory(dir=MODEL_DIR, prefix=".download-") as staging:
        downloaded = Path(model_file_download(
            MODEL_ID, filename, revision="master", local_dir=staging,
        ))
        if downloaded.stat().st_size != expected_size:
            raise ValueError(f"{filename} 文件大小校验失败")
        with downloaded.open("rb") as model:
            if hashlib.file_digest(model, "sha256").hexdigest() != expected_hash:
                raise ValueError(f"{filename} SHA-256 校验失败")
        downloaded.replace(path)
    print(f"已存到 model/{filename}", flush=True)
    return path


if __name__ == "__main__":
    for filename in DEFAULT_MODELS:
        print(download_model(filename))
