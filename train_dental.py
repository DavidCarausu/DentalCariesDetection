from ultralytics import YOLO
import os


def start_training():
    # Verificăm dacă există un antrenament de reluat
    checkpoint = r'D:\Facultate\piP\runs\segment\dental_run\weights\last.pt'

    if os.path.exists(checkpoint):
        print("Reluăm de la ultimul punct salvat...")
        model = YOLO(checkpoint)
        resume = True
    else:
        print("Începem antrenament nou...")
        model = YOLO('yolo11m-seg.pt')
        resume = False

    model.train(
        data='data.yaml',
        epochs=100,
        imgsz=1024,  # Rezoluție bună pentru radiografii
        batch=4,  # Sigur pentru 8GB VRAM la 1024px
        device=0,  # GPU-ul tău 2060 Super
        save=True,
        save_period=1,  # Salvează la fiecare epocă (protecție pană curent)
        project='runs/segment',
        name='dental_run',
        resume=resume,
        rect=True  # Eficient pentru imagini de mărimi diferite
    )


def continue_training():
    # Calea exactă către folderul tău dental_run13
    # Am folosit calea pe care mi-ai dat-o
    checkpoint = r'D:\Facultate\piP\runs\segment\runs\segment\dental_run13\weights\last.pt'

    if os.path.exists(checkpoint):
        print(f"S-a găsit punctul de salvare: {checkpoint}")
        print("Reluăm antrenamentul de la epoca 100...")

        # Încărcăm modelul direct din checkpoint-ul salvat
        model = YOLO(checkpoint)

        # Pornim antrenamentul
        model.train(
            data='data.yaml',
            epochs=200,  # PUNEM 200: Modelul vede că a făcut 100 și va continua până la 200
            imgsz=1024,
            batch=4,
            device=0,
            save=True,
            save_period=1,
            project='runs/segment',
            name='dental_run13',  # Păstrăm numele ca să continue în același folder
            resume=True,  # Spune modelului să încarce starea optimizatorului
            rect=True
        )
    else:
        print("EROARE: Nu am găsit fișierul last.pt la calea specificată!")
        print(f"Calea verificată a fost: {checkpoint}")

if __name__ == '__main__':
    continue_training()