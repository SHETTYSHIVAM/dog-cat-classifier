from fastapi import FastAPI, UploadFile, File
from model import train_model, predict_model
from fastapi.responses import JSONResponse
from PIL import Image
import io

app = FastAPI()

@app.post("/train")
def train():
    history = train_model()
    return {"message": "Model trained", "accuracy": history.get("accuracy", []), "val_accuracy": history.get("val_accuracy", [])}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read()))
    result = predict_model(image)
    return JSONResponse(content=result)
