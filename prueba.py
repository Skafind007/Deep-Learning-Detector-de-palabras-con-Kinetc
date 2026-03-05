import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# --- 1. CONFIGURACIÓN ---
IMG_SIZE = 28
CLASES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'] 

# Cargamos tu nuevo modelo estrella
try:
    modelo = load_model('modelo_robusto_7letras.h5')
    print("Modelo inteligente cargado correctamente.")
except:
    print(" Error: No se encontró 'modelo_robusto_7letras.h5'.")
    exit()

def probar_lector(ruta_imagen):
    img_original = cv2.imread(ruta_imagen)
    if img_original is None:
        print("Error: Imagen no encontrada.")
        return

    # --- 2. PROCESAMIENTO PARA SEGMENTACIÓN ---
    gris = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
    
    # Usamos el mismo umbral que en el entrenamiento (Fondo negro, letra blanca)
    _, thresh = cv2.threshold(gris, 50, 255, cv2.THRESH_BINARY)

    # Encontrar contornos de las letras
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Ordenar de izquierda a derecha para leer la palabra correctamente
    contornos = sorted(contornos, key=lambda c: cv2.boundingRect(c)[0])

    palabra_final = ""
    
    # --- 3. RECORTE Y PREDICCIÓN POR LETRA ---
    for i, c in enumerate(contornos):
        x, y, w, h = cv2.boundingRect(c)

        # Filtrar ruidos o manchas pequeñas
        if w > 5 and h > 5:
            # Extraer solo la letra
            recorte = thresh[y:y+h, x:x+w]

            # EL TRUCO: Crear lienzo cuadrado para que la letra no se deforme
            # (Igual que hicimos en el generador de datos)
            margen = 20
            tamanio = max(w, h) + margen
            lienzo = np.zeros((tamanio, tamanio), dtype="uint8")
            off_x, off_y = (tamanio - w) // 2, (tamanio - h) // 2
            lienzo[off_y:off_y+h, off_x:off_x+w] = recorte

            # Preparar para la IA (28x28, Normalizado)
            final = cv2.resize(lienzo, (IMG_SIZE, IMG_SIZE))
            final = final.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.0

            # Predicción
            pred = modelo.predict(final, verbose=0)
            indice = np.argmax(pred)
            confianza = pred[0][indice] * 100
            
            letra_detectada = CLASES[indice]
            palabra_final += letra_detectada
            
            # Dibujar en la imagen original para ver el resultado
            cv2.rectangle(img_original, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(img_original, f"{letra_detectada} ({confianza:.0f}%)", 
                        (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    print(f"\n📢 RESULTADO DE LA IA: {palabra_final}")
    
    # Mostrar la imagen con las detecciones
    cv2.imshow("Lector Pro 7 Letras", img_original)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# --- 4. EJECUCIÓ ---
probar_lector('a17.png')