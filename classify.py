from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import io

# fastapi app
app = FastAPI()

# load the model
MODEL_PATH = "catdog_densenet_model.h5"
model = load_model(MODEL_PATH)

# Define image size
IMG_SIZE = (224, 224)

# prediction section
@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    try:
        # read image bytes
        contents = await file.read()
        
        # convert bytes - PIL image
        img = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # resixe to match model
        img = img.resize(IMG_SIZE)
        
        # convert to numpy array and scale
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)  # shape (1, 224, 224, 3)
        
        # predict
        prediction = model.predict(img_array)
        
        # interpret result (cat or dog)
        # Get the scalar prediction value
        pred_value = float(prediction[0][0])  # extract the single number

        if pred_value > 0.5:
            label = "Cat"
            confidence = pred_value
        else:
            label = "Dog"
            confidence = 1 - pred_value
            
        # return result
        return JSONResponse({
            "filename": file.filename,
            "prediction": label,
            "confidence": round(confidence, 3)
        })
        
    # error measures
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)    