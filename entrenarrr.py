import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# --- 1. CONFIGURACIÓN ---
IMG_SIZE = 28
PATH_DATASET = "dataset_aumentado" 
CLASES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def cargar_datos():
    imagenes = []
    etiquetas = []
    
    for idx, letra in enumerate(CLASES):
        carpeta = os.path.join(PATH_DATASET, letra)
        if not os.path.exists(carpeta): 
            print(f" Advertencia: Carpeta {letra} no encontrada.")
            continue
        
        print(f"Cargando clase {letra}...")
        for img_name in os.listdir(carpeta):
            img_path = os.path.join(carpeta, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                imagenes.append(img)
                etiquetas.append(idx)
                
    return np.array(imagenes), np.array(etiquetas)

# --- 2. PREPROCESAMIENTO ---
X, y = cargar_datos()
X, y = shuffle(X, y, random_state=42)

# Split manual para tener un set de TEST puro (que la red nunca vea en entrenamiento)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

# Normalización y Reshape
X_train = X_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.0
X_test = X_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.0

print(f"\n Dataset listo. Entrenamiento: {len(X_train)} | Test: {len(X_test)}")

# --- 3. ARQUITECTURA CNN PROFUNDA (ESTILO VGG/RESNET) ---
model = models.Sequential([
    # Bloque 1: Captura de trazos básicos
    layers.Conv2D(32, (3, 3), padding='same', input_shape=(28, 28, 1)),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Bloque 2: Captura de ángulos y curvas
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Bloque 3: Captura de formas globales (Letra completa)
    layers.Conv2D(128, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.4),

    # Capas Densas de Clasificación
    layers.Flatten(),
    layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(len(CLASES), activation='softmax') 
])

# Optimizador con decaimiento de aprendizaje
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
              loss='sparse_categorical_crossentropy', 
              metrics=['accuracy'])

# --- 4. CALLBACKS DE INGENIERÍA ---
# Detiene si no mejora y reduce la velocidad si se estanca
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.00001)

print("\nIniciando entrenamiento de alta precisión...")

history = model.fit(X_train, y_train, 
                    epochs=25, 
                    batch_size=64, 
                    validation_split=0.3, 
                    callbacks=[early_stop, reduce_lr],
                    verbose=1)

# --- 5. EVALUACIÓN Y MATRIZ DE CONFUSIÓN ---
model.save('modelo_robusto_7letras.h5')

print("\n Generando Matriz de Confusión...")
y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=CLASES, yticklabels=CLASES)
plt.title('Matriz de Confusión - Análisis de Errores ')
plt.show()

print("\n Resultados finales en datos reales (Test):")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Precisión Final: {test_acc*100:.2f}%")