import os
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
from imutils import paths
from tensorflow.keras.preprocessing.image import img_to_array

def set_seed(seed_value: int = 42):
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)
    import tensorflow as tf
    tf.random.set_seed(seed_value)

def load_and_preprocess_data(dataset_path: str, width: int = 40, height: int = 40):
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Diretório de dados não encontrado: {dataset_path}")

    image_paths = sorted(list(paths.list_images(dataset_path)))
    if not image_paths:
        raise ValueError(f"Nenhuma imagem encontrada em {dataset_path}")

    random.shuffle(image_paths)

    images = []
    labels = []

    for image_path in image_paths:
        file_bytes = np.fromfile(image_path, dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            continue
            
        image = cv2.resize(image, (width, height))
        image = img_to_array(image)

        images.append(image)

        label_str = image_path[-7:-4]
        label = 1 if label_str == "pos" else 0
        labels.append(label)
    X = np.array(images, dtype="float") / 255.0
    y = np.array(labels)

    return X, y

def plot_training_history(H, epochs: int, save_path: str):
    plt.style.use("ggplot")
    plt.figure()
    
    plt.plot(np.arange(0, epochs), H.history["loss"], label="train_loss")
    plt.plot(np.arange(0, epochs), H.history["val_loss"], label="val_loss")
    plt.plot(np.arange(0, epochs), H.history["accuracy"], label="train_acc")
    plt.plot(np.arange(0, epochs), H.history["val_accuracy"], label="val_acc")
    
    plt.title("Training Loss and Accuracy")
    plt.xlabel("Epoch #")
    plt.ylabel("Loss/Accuracy")
    plt.legend(loc="lower left")
    
    plt.savefig(save_path)
    plt.close()
