# EnviroMat Waste Classifier

A REST API that classifies a photo of waste into one of 9 material types. It runs a CNN + Transformer hybrid model, quantized to INT8 ONNX, on CPU with FastAPI and is deployed on Render.


## Classes

Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, Vegetation


## Model

| Item | Value |
|---|---|
| Backbones | ConvNeXt-Tiny and Swin-Tiny (features concatenated) |
| Head | LayerNorm, Dropout, Linear 512, GELU, Dropout, Linear 9 |
| Input | 224 × 224 RGB, ImageNet normalization |
| Parameters | about 56 million |
| Deployed file | `model_int8.onnx` (dynamic INT8, about 60 MB) |


## Project structure

| File | Purpose |
|---|---|
| `app.py` | FastAPI inference server |
| `model_int8.onnx` | Quantized model |
| `classes.json` | Class names and preprocessing settings |
| `train_enviromat.ipynb` | Colab training notebook |
| `export_onnx.py` | Converts `best_model.pt` to INT8 ONNX |
| `Dockerfile`, `requirements.txt` | Deployment |


## Run locally

```bash
git clone https://github.com/SwagatoRana/enviromat-yolo-service.git
cd enviromat-yolo-service
pip install -r requirements.txt
uvicorn app:app --port 10000
```

With Docker:

```bash
docker build -t enviromat .
docker run -p 10000:10000 enviromat
```


## API

Interactive documentation is available at `/docs`.


### `GET /`

Health check. Returns the status and class list.


### `POST /predict`

Send the image as multipart form data in the `file` field (maximum 10 MB).

```bash
curl -X POST http://localhost:10000/predict \
  -H "x-api-key: YOUR_SECRET" \
  -F "file=@bottle.jpg"
```

Example response (illustrative values):

```json
{"label": "Plastic", "confidence": 0.9421}
```


| Status | Meaning |
|---|---|
| 400 | The file is not a valid image |
| 401 | Missing or wrong API key |
| 413 | Image larger than 10 MB |


## Configuration

| Variable | Description |
|---|---|
| `API_SECRET` | If set, `/predict` requires a matching `x-api-key` header. If unset, the endpoint is open. |
| `PORT` | Server port, default 10000 |


## Dataset

[RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste): 4,752 images of waste photographed at a landfill site in Wollongong, Australia, in 9 classes. The notebook uses a stratified 70/15/15 train, validation and test split.
