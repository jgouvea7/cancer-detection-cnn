import os
import sys
import argparse
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cancer_model.keras")
WIDTH = 40
HEIGHT = 40

def predict_image(image_path: str, model_path: str = MODEL_PATH):
    if not os.path.exists(model_path):
        print(f"Modelo não encontrado em {model_path}. Por favor rode src/train.py primeiro.")
        return
        
    if not os.path.exists(image_path):
        print(f"A imagem testada não foi encontrada: {image_path}")
        return

    file_bytes = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    
    if image is None:
        print(f"Não foi possível ler a imagem {image_path}. O arquivo pode estar corrompido ou o caminho é inválido.")
        return

    output = image.copy()

    image = cv2.resize(image, (WIDTH, HEIGHT))
    image = img_to_array(image)
    image = np.array(image, dtype="float") / 255.0

    image = np.expand_dims(image, axis=0)

    print("Carregando modelo pré-treinado...")
    model = load_model(model_path)

    print("Fazendo inferência...")
    preds = model.predict(image)[0]

    idx = np.argmax(preds)
    label = "Positivo (Cancer)" if idx == 1 else "Negativo (Normal)"
    prob = preds[idx] * 100

    print(f"\n[RESULTADO]")
    print(f"Caminho da Imagem:  {image_path}")
    print(f"Diagnóstico:        {label}")
    print(f"Confiança:          {prob:.2f}%\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Realiza predição numa imagem fornecida com a CNN de câncer.")
    parser.add_argument("image", type=str, help="Caminho relativo ou absoluto da imagem de teste.")
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Caminho alterantivo para o modelo treinado (Opcional).")
    args = parser.parse_args()

    predict_image(args.image, args.model)
