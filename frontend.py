import streamlit as st
import requests
from PIL import Image
import io

# Configurare pagină
st.set_page_config(page_title="YOLO Object Detection", layout="centered")

st.title("🔍 Detectare Obiecte cu YOLO")
st.markdown("Încarcă o imagine folosind **Drag & Drop** pentru a testa modelul `best.pt`.")

# Zona de Drag & Drop
uploaded_file = st.file_uploader("Alege o imagine...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Împărțim ecranul în două coloane
    col1, col2 = st.columns(2)

    # Afișăm imaginea originală în stânga
    image = Image.open(uploaded_file)
    with col1:
        st.header("Imagine Originală")
        st.image(image, use_container_width=True)

    # Butonul de procesare
    if st.button("Detectează Obiecte", type="primary"):
        with st.spinner("Se procesează imaginea..."):
            try:
                # Pregătim fișierul pentru trimitere la backend
                # Resetăm pointerul fișierului la început
                uploaded_file.seek(0)
                files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}

                # Trimitem request POST către backend-ul FastAPI
                response = requests.post("http://localhost:8000/predict", files=files)

                if response.status_code == 200:
                    # Convertim răspunsul (bytes) înapoi în imagine
                    result_image = Image.open(io.BytesIO(response.content))

                    # Afișăm rezultatul în dreapta
                    with col2:
                        st.header("Rezultat Detecție")
                        st.image(result_image, use_container_width=True)
                else:
                    st.error(f"Eroare de la server: {response.status_code}")

            except requests.exceptions.ConnectionError:
                st.error("Nu s-a putut conecta la backend. Verifică dacă `backend.py` rulează.")