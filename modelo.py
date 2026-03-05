import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import shutil

# --- EN LA CONFIGURACIÓN ---
CARPETA_SALIDA = "dataset_aumentado"

# --- ANTES DE EMPEZAR LA GENERACIÓN ---
if os.path.exists(CARPETA_SALIDA):
    print(f" Limpiando carpeta antigua de datos...")
    shutil.rmtree(CARPETA_SALIDA) # Borra la carpeta completa y todo su contenido

os.makedirs(CARPETA_SALIDA) # La vuelve a crear vacía
# --- CONFIGURACIÓN ---
IMG_SIZE = 28  
VARIACIONES_POR_IMAGEN = 170  
PATH_TRAIN = "train" 
CARPETA_SALIDA = "dataset_aumentado"
CLASES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']  

if not os.path.exists(CARPETA_SALIDA):
    os.makedirs(CARPETA_SALIDA)

# --- 1. GENERADOR GEOMÉTRICO ---
datagen = ImageDataGenerator(
    rotation_range=15,      
    width_shift_range=0.1, 
    height_shift_range=0.1,
    shear_range=0.1,       
    zoom_range=0.1,         
    fill_mode='constant',   
    cval=0                  
)

# --- 2. PROCESAMIENTO CON AUTO-RECORTE ---
def preprocesar_y_recortar(img_bgr):
    """Detecta la letra, elimina el fondo negro sobrante y centra en 28x28."""
    # Convertir a gris
    gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Binarizar para resaltar el trazo
    _, thresh = cv2.threshold(gris, 40, 255, cv2.THRESH_BINARY)
    
    # Encontrar el contorno de la letra
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contornos:
        return None
    
    # Obtener el cuadro de la letra más grande
    c = max(contornos, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    
    # Recortar la letra
    recorte = thresh[y:y+h, x:x+w]
    
    # Crear un lienzo cuadrado con margen (padding) para que no toque los bordes
    margen = 20
    tamanio_cuadrado = max(w, h) + margen
    lienzo = np.zeros((tamanio_cuadrado, tamanio_cuadrado), dtype="uint8")
    
    # Centrar el recorte en el lienzo
    offset_x = (tamanio_cuadrado - w) // 2
    offset_y = (tamanio_cuadrado - h) // 2
    lienzo[offset_y:offset_y+h, offset_x:offset_x+w] = recorte
    
    # Redimensionar al estándar 28x28
    return cv2.resize(lienzo, (IMG_SIZE, IMG_SIZE))

# --- 3. GENERACIÓN MASIVA ---
for letra in CLASES:
    carpeta_in = os.path.join(PATH_TRAIN, letra)
    carpeta_out = os.path.join(CARPETA_SALIDA, letra)
    
    if not os.path.exists(carpeta_in): 
        print(f" Saltando {letra}: Carpeta no encontrada.")
        continue
    
    if not os.path.exists(carpeta_out): 
        os.makedirs(carpeta_out)
    
    archivos = [f for f in os.listdir(carpeta_in) if f.endswith(('.png', '.jpg', '.jpeg'))]
    print(f" Procesando {letra}: {len(archivos)} originales -> Generando {len(archivos) * VARIACIONES_POR_IMAGEN} variantes.")
    
    for archivo in archivos:
        img_original = cv2.imread(os.path.join(carpeta_in, archivo))
        if img_original is None: continue

        # 1. Limpiar y recortar
        letra_lista = preprocesar_y_recortar(img_original)
        
        if letra_lista is not None:
            # 2. Formato para Keras
            x = letra_lista.reshape((1, IMG_SIZE, IMG_SIZE, 1))
            
            # 3. Generar y guardar las 150 variantes
            i = 0
            for batch in datagen.flow(x, batch_size=1,
                                     save_to_dir=carpeta_out,
                                     save_prefix=f"aug_{letra}_{archivo.split('.')[0]}",
                                     save_format='png'):
                i += 1
                if i >= VARIACIONES_POR_IMAGEN:
                    break 

print(f"\n ¡Dataset generado '{CARPETA_SALIDA}'.")