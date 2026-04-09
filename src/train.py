import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from src.model import ModelCNN
from src.utils import set_seed, load_and_preprocess_data, plot_training_history

EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WIDTH = 40
HEIGHT = 40
DEPTH = 3
TEST_SIZE = 0.25
SEED = 42

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "data", "train")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "cancer_model.keras")
PLOT_SAVE_PATH = os.path.join(BASE_DIR, "models", "training_history.png")


def main():
    set_seed(SEED)
    try:
        X, y = load_and_preprocess_data(DATASET_PATH, width=WIDTH, height=HEIGHT)
    except Exception as e:
        print(f"Falha ao carregar imagens. Verifique se o diretório existe e possui arquivos compatíveis. Erro: {e}")
        return

    num_classes = len(np.unique(y))
    print(f"Dados carregados com sucesso: {len(X)} imagens encontradas.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED
    )
    y_train = to_categorical(y_train, num_classes=num_classes)
    y_test = to_categorical(y_test, num_classes=num_classes)

    aug = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest"
    )

    print("Compilando o modelo...")
    model = ModelCNN.build(width=WIDTH, height=HEIGHT, depth=DEPTH, classes=num_classes)
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        ModelCheckpoint(MODEL_SAVE_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1)
    ]
    print("Iniciando Treinamento...")
    history = model.fit(
        aug.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_test, y_test),
        steps_per_epoch=len(X_train) // BATCH_SIZE if len(X_train) >= BATCH_SIZE else 1,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    print("\nTreinamento Concluído.")

    print("\nAvaliando a rede configurada...")
    predictions = model.predict(X_test, batch_size=BATCH_SIZE)
    
    print(classification_report(y_test.argmax(axis=1), predictions.argmax(axis=1), target_names=["negativo", "positivo"]))
    
    print(f"Salvando gráfico de histórico de aprendizado em: {PLOT_SAVE_PATH}")
    plot_training_history(history, len(history.history['loss']), PLOT_SAVE_PATH)


if __name__ == "__main__":
    main()
