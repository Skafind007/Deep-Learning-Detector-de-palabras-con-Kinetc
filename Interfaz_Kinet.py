import cv2
import mediapipe as mp
import numpy as np
import tkinter as tk
import time
import math

# 1. Configuración de Pantalla
root = tk.Tk()
sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
root.destroy()

# 2. IA Configuración
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.9, min_tracking_confidence=0.9)

# 3. Variables de Caligrafía
canvas = np.zeros((sh, sw, 3), np.uint8) # Fondo negro donde se guardan los trazos
last_point = None
smooth_x, smooth_y = 0, 0
alpha = 0.15 
color_pincel = (0, 255, 0)
grosor = 6
save_cooldown = 0
fist_start_time = None 
flip_h = True 

# Animaciones
flash_timer = 0
show_msg_timer = 0

# --- BOTONES CENTRADOS ---
ancho_b, alto_b, espacio = 130, 50, 20
labels = [((0, 255, 0), "VERDE"), ((0, 0, 255), "ROJO"), ((255, 0, 0), "AZUL"), ((180, 180, 180), "GUARDAR")]
total_w = (ancho_b * len(labels)) + (espacio * (len(labels)-1))
start_x = (sw // 2) - (total_w // 2)

botones = []
for i, (col, txt) in enumerate(labels):
    x1 = start_x + (i * (ancho_b + espacio))
    botones.append((x1, 20, x1 + ancho_b, 20 + alto_b, col, txt))

window_name = "CALIGRAFIA DIGITAL"
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

cap = cv2.VideoCapture(1) 

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    if flip_h: frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LANCZOS4)
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # --- DIBUJAR BOTONES SUPERIORES ---
    for (x1, y1, x2, y2, col, txt) in botones:
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.putText(frame, txt, (x1 + 10, y1 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            index_up = lm[8].y < lm[6].y
            middle_up = lm[12].y < lm[10].y
            
            tx, ty = lm[8].x * sw, lm[8].y * sh
            smooth_x = (alpha * tx) + ((1 - alpha) * smooth_x)
            smooth_y = (alpha * ty) + ((1 - alpha) * smooth_y)
            puntero = (int(smooth_x), int(smooth_y))

            # 1. BORRAR (Puño cerrado 2 seg)
            if not index_up and not middle_up:
                if fist_start_time is None: fist_start_time = time.time()
                t = time.time() - fist_start_time
                progreso = min(t / 2.0, 1.0)
                cv2.ellipse(frame, puntero, (45, 45), 0, 0, int(progreso * 360), (0, 0, 255), 5)
                cv2.putText(frame, "BORRANDO...", (puntero[0]-60, puntero[1]-65), 1, 1.2, (0, 0, 255), 2)
                if t >= 2.0:
                    canvas = np.zeros((sh, sw, 3), np.uint8)
                    fist_start_time = None
                last_point = None

            # 2. NAVEGAR
            elif index_up and middle_up:
                fist_start_time = None
                cv2.circle(frame, puntero, 20, (255, 255, 255), 2)
                for (x1, y1, x2, y2, col, txt) in botones:
                    if x1 < puntero[0] < x2 and y1 < puntero[1] < y2:
                        if txt == "GUARDAR" and time.time() > save_cooldown:
                            # --- AJUSTE AQUÍ: Se guarda SOLO el canvas (fondo negro + trazos) ---
                            cv2.imwrite(f"trazos_{int(time.time())}.png", canvas)
                            flash_timer, show_msg_timer, save_cooldown = 5, 30, time.time() + 2
                        elif txt != "GUARDAR": color_pincel = col
                last_point = None

            # 3. ESCRIBIR
            elif index_up and not middle_up:
                fist_start_time = None
                if last_point is not None:
                    cv2.line(canvas, last_point, puntero, color_pincel, grosor)
                last_point = puntero
            else:
                fist_start_time = None
                last_point = None

    # Mezcla para la visualización en vivo
    combined = cv2.addWeighted(frame, 0.6, canvas, 1, 0)
    
    # --- UI: MENÚ INFERIOR Y ESTADO ---
    cv2.rectangle(combined, (0, sh-40), (sw, sh), (0,0,0), -1)
    ayuda = " [F]: Espejo  |  [C]: Limpiar Todo  |  [Q]: Salir"
    cv2.putText(combined, ayuda, (20, sh-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # Indicador de color
    cv2.circle(combined, (sw - 60, sh - 70), 25, color_pincel, -1)
    cv2.circle(combined, (sw - 60, sh - 70), 27, (255, 255, 255), 2)
    cv2.putText(combined, "ACTIVO", (sw - 100, sh - 110), 1, 1, (255,255,255), 1)

    # Animaciones
    if flash_timer > 0:
        combined[:,:] = 255
        flash_timer -= 1
    if show_msg_timer > 0:
        cv2.putText(combined, "TRAZOS GUARDADOS!", (sw//2 - 200, sh//2), cv2.FONT_HERSHEY_TRIPLEX, 1.2, (0, 255, 0), 2)
        show_msg_timer -= 1

    cv2.imshow(window_name, combined)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'): break
    if key == ord('c'): canvas = np.zeros((sh, sw, 3), np.uint8)
    if key == ord('f'): flip_h = not flip_h

cap.release()
cv2.destroyAllWindows()