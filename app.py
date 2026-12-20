import io
import json
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # protects the 512 MB limit from huge uploads

with open("classes.json") as f:
    meta = json.load(f)
CLASSES = meta["classes"]
S = meta["img_size"]
MEAN = np.array(meta["mean"], dtype=np.float32).reshape(3, 1, 1)
STD = np.array(meta["std"], dtype=np.float32).reshape(3, 1, 1)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.enable_cpu_mem_arena = False  # don't let ONNX Runtime pre-reserve memory
opts.enable_mem_pattern = False
session = ort.InferenceSession("model_int8.onnx", opts, providers=["CPUExecutionProvider"])
INPUT_NAME = session.get_inputs()[0].name

API_SECRET = os.environ.get("API_SECRET")
app = FastAPI(title="EnviroMat Waste Classifier")


def preprocess(img: Image.Image) -> np.ndarray:
    # Same as training eval_tf: Resize((S, S)) -> ToTensor -> Normalize(MEAN, STD)
    img = img.resize((S, S), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((arr - MEAN) / STD)[None].astype(np.float32)


def classify(arr: np.ndarray):
    logits = session.run(None, {INPUT_NAME: arr})[0][0]
    e = np.exp(logits - logits.max())
    return e / e.sum()


@app.get("/")
def health():
    return {"status": "ok", "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), x_api_key: str = Header(default=None)):
    if API_SECRET and x_api_key != API_SECRET:
        raise HTTPException(status_code=401, detail="Invalid API key")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")
    try:
        img = Image.open(io.BytesIO(data))
        img.draft("RGB", (S * 2, S * 2))  # JPEG: decode at reduced size, saves memory
        img = img.convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image")

    probs = await run_in_threadpool(lambda: classify(preprocess(img)))
    top = int(probs.argmax())
    return {"label": CLASSES[top], "confidence": round(float(probs[top]), 4)}