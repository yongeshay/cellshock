"""Downloads open-source model files once and caches them (GitHub Actions caches this folder between runs)."""
import os, tarfile, urllib.request

CACHE = os.environ.get("MODELS_DIR", os.path.expanduser("~/.cache/cellshock-models"))
FILES = {
    "kokoro-v1.0.int8.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "vit_b_32-laion2b_e16-af8dbd0c.pth": "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/vit_b_32-laion2b_e16-af8dbd0c.pth",
    "sherpa-onnx-zipformer-en-2023-06-26": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-en-2023-06-26.tar.bz2",
}


def path(name):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, name)
    if not os.path.exists(p):
        url = FILES[name]; print("downloading", url)
        tmp = p + (".tar.bz2" if url.endswith(".tar.bz2") else ".part")
        urllib.request.urlretrieve(url, tmp)
        if url.endswith(".tar.bz2"):
            with tarfile.open(tmp) as t: t.extractall(CACHE, filter="data")
            os.remove(tmp)
        else:
            os.replace(tmp, p)
    return p


if __name__ == "__main__":   # image build: fetch every model once, so no run downloads one
    for name in FILES: print(name, "->", path(name))
