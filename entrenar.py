import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils import shuffle

# --- 1. CONFIGURACIÓN ---
IMG_SIZE = 28
PATH_DATASET = "dataset_aumentado" 
CLASES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'] 
def cargar_datos():
    imagenes = []
    etiquetas = []
    
    for idx, letra in enumerate(CLASES):
        carpeta = os.path.join(PATH_DATASET, letra)
        if not os.path.exists(carpeta): 
            print(f"⚠️ Advertencia: Carpeta {letra} no encontrada.")
            continue
        
        print(f"Cargando clase {letra}...")
        for img_name in os.listdir(carpeta):
            img_path = os.path.join(carpeta, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # Ya deberían ser 28x28 por el generador, pero aseguramos
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                imagenes.append(img)
                etiquetas.append(idx)
                
    return np.array(imagenes), np.array(etiquetas)

# --- 2. PREPROCESAMIENTO ---
X, y = cargar_datos()

# Mezcla aleatoria fundamental para que el split de validación sea justo
X, y = shuffle(X, y, random_state=42)

# Normalización (0 a 1) y reshape para CNN
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.0

print(f"\n Dataset cargado: {len(X)} imágenes listas para el entrenamiento.")

# --- 3. ARQUITECTURA CNN ---
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.Flatten(),
    
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5), # Aumentamos un poco el dropout para mayor robustez
    layers.Dense(len(CLASES), activation='softmax') 
])

model.compile(optimizer='adam', 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# --- 4. ENTRENAMIENTO CON EARLY STOPPING ---
# Este callback detiene el entrenamiento si el modelo deja de mejorar en validación
callback = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', 
    patience=5,          # Espera 5 épocas sin mejora antes de parar
    restore_best_weights=True
)

print("\n Iniciando entrenamiento...")

history = model.fit(X, y, 
                    epochs=50, 
                    batch_size=32, 
                    validation_split=0.2, 
                    callbacks=[callback],
                    verbose=1)

# --- 5. GUARDAR RESULTADO ---
model.save('modelo_robusto_7letras.h5')

print("\n--- RESULTADOS FINALES ---")
final_acc = history.history['accuracy'][-1] * 100
final_val_acc = history.history['val_accuracy'][-1] * 100
print(f" Precisión Entrenamiento: {final_acc:.2f}%")
print(f" Precisión Validación (Real): {final_val_acc:.2f}%")

