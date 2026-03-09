import io
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
from ultralytics import YOLO
from PIL import Image
import numpy as np

app = FastAPI()

# 1. Încărcăm modelul antrenat
# Asigură-te că best.pt este în același director
try:
    model = YOLO("best.pt")
    print("Modelul best.pt a fost încărcat cu succes!")
except Exception as e:
    print(f"Eroare la încărcarea modelului: {e}")
    # Fallback la un model standard dacă nu găsește best.pt, doar pentru test
    model = YOLO("yolov8n.pt")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Endpoint care primește o imagine, o trece prin YOLO și returnează imaginea adnotată.
    """
    # 2. Citim fișierul uploadat
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data))

    # 3. Facem inferența (predicția)
    results = model(image)

    # 4. Procesăm rezultatul pentru a-l trimite înapoi
    # 'plot()' desenează bounding boxes pe imagine și returnează un numpy array (BGR)
    res_plotted = results[0].plot(labels=False, conf=False)

    # Convertim din BGR (format OpenCV) în RGB (format Pillow/Web)
    res_plotted_rgb = res_plotted[..., ::-1]

    # Transformăm array-ul înapoi în imagine
    result_image = Image.fromarray(res_plotted_rgb)

    # Salvăm imaginea într-un buffer de bytes pentru a o trimite prin API
    img_byte_arr = io.BytesIO()
    result_image.save(img_byte_arr, format="JPEG")
    img_byte_arr.seek(0)

    # Returnăm imaginea direct ca răspuns HTTP
    return Response(content=img_byte_arr.getvalue(), media_type="image/jpeg")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)