# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "torchvision", "transformers>=5.2", "peft>=0.18", "accelerate", "pillow", "numpy", "huggingface_hub"]
# ///
"""Live AR try-on in the browser: jewellery follows your hand or face.

    uv run web.py            then allow the camera in the page that opens

Tracking and drawing run in the browser (MediaPipe and three.js, loaded from jsDelivr). "Ask the judge" sends one cropped
frame to this program on the same computer (needs model/lora). Nothing else is sent, and nothing is saved unless you press
"Take photo".
The tracking models are downloaded from Google into model/mediapipe the first time.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import urllib.request
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "model" / "mediapipe"
GOOGLE = "https://storage.googleapis.com/mediapipe-models/"
TRACKERS = {f"{name}.task": f"{GOOGLE}{name}/{name}/float16/latest/{name}.task" for name in ("hand_landmarker", "face_landmarker")}
TRACKERS["pose_landmarker_lite.task"] = GOOGLE + "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
TRACKERS["selfie_multiclass_256x256.tflite"] = GOOGLE + "image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite"
one_at_a_time = threading.Lock()


def judge_text(png: bytes, adapter: str) -> str:
    if not Path(adapter).exists():
        return "The trained model is not in model/lora, so there is no verdict. The try-on works without it."
    from PIL import Image

    from demo import explain, judge

    with one_at_a_time:
        return explain(judge(Image.open(io.BytesIO(png)).convert("RGB"), adapter))


def handler(adapter: str, test_image: Path | None):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(ROOT / "web"), **k)

        def translate_path(self, path):
            name = path.split("?")[0]
            if name == "/models/ear.onnx":   # our own earlobe model (ear/train_ear.py); the page manages without it
                return str(ROOT / "model" / "ear" / "ear.onnx")
            if name in {f"/models/{n}" for n in TRACKERS}:
                return str(MODELS / name.rsplit("/", 1)[1])
            if name == "/test.jpg" and test_image:
                return str(test_image)
            return super().translate_path(path)

        def do_POST(self):
            # only pages served by this program may use the judge
            here = f"127.0.0.1:{self.server.server_port}"
            if self.path != "/judge" or self.headers.get("Host") != here or self.headers.get("Origin") != f"http://{here}":
                return self.send_error(403)
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size < 8_000_000:
                return self.send_error(413)
            try:
                text = judge_text(base64.b64decode(self.rfile.read(size)), adapter)
            except Exception as e:  # shown on the page
                text = f"The judge could not run: {e}"
            body = json.dumps({"text": text}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--adapter", default=str(ROOT / "model" / "lora"))
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--test-image", type=Path, help="serve this picture for ?test=<product> instead of using the camera")
    a = ap.parse_args()
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, url in TRACKERS.items():
        if not (MODELS / name).exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(url, MODELS / name)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(a.adapter, a.test_image))
    url = f"http://127.0.0.1:{a.port}/"
    print("open", url, "(Ctrl+C to stop)", flush=True)
    if not a.no_open:
        webbrowser.open(url)
    server.serve_forever()


if __name__ == "__main__":
    main()
