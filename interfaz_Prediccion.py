import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import messagebox, scrolledtext
from PIL import Image, ImageTk
import os
import threading 

try:
    import pyttsx3
    voice_available = True
    print(" Motor de voz pyttsx3 cargado correctamente.")
except ImportError:
    voice_available = False
    print(" No se encontró pyttsx3. Instálalo con: pip install pyttsx3")


IMG_SIZE = 28
CLASES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PATH_CAPTURAS = "." 


COLOR_BG = "#0f172a"        
COLOR_CARD = "#1e293b"     
COLOR_ACCENT = "#10b981"  
COLOR_TEXT = "#f8fafc"     
COLOR_SECONDARY = "#64748b"
COLOR_ORDER = "#3b82f6"     

try:
    modelo = load_model('modelo_robusto_7letras.h5')
    print(" Inteligencia Artificial en línea.")
except Exception as e:
    print(f" Error: Modelo no encontrado. {e}")
    modelo = None

class ModernOCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SISTEMA DE DEEP LEARNING")
        self.root.geometry("1280x800")
        self.root.configure(bg=COLOR_BG)
        
        # Variables de estado
        self.seleccionados = {}       
        self.orden_seleccion = []     
        self.labels_orden = {}        
        
        # ---TITULO ---
        self.header = tk.Frame(root, bg=COLOR_BG, pady=20)
        self.header.pack(fill=tk.X)
        
        tk.Label(self.header, text="CONSTRUCTOR DE FRASES ", 
                 font=("Poppins", 26, "bold"), fg=COLOR_ACCENT, bg=COLOR_BG).pack()
        tk.Label(self.header, text="Selecciona las capturas en orden para formar la frase", 
                 font=("Lato", 12), fg=COLOR_SECONDARY, bg=COLOR_BG).pack()

        # --- BARRA DE HERRAMIENTAS ---
        self.toolbar = tk.Frame(root, bg=COLOR_CARD, pady=10)
        self.toolbar.pack(fill=tk.X, padx=30, pady=10)
        
        btn_style = {"font": ("Poppins", 10, "bold"), "padx": 25, "pady": 10, "cursor": "hand2", "bd": 0}
        
        self.btn_reload = tk.Button(self.toolbar, text=" ACTUALIZAR GALERÍA", 
                                   command=self.cargar_galeria, bg=COLOR_SECONDARY, fg="white", **btn_style)
        self.btn_reload.pack(side=tk.LEFT, padx=20)
        
        self.btn_process = tk.Button(self.toolbar, text=" PROCESAR EN ORDEN", 
                                    command=self.generar_frase, bg=COLOR_ACCENT, fg=COLOR_BG, **btn_style)
        self.btn_process.pack(side=tk.LEFT, padx=5)

        # --- CONTENEDOR DE GALERÍA 
        self.main_container = tk.Frame(root, bg=COLOR_BG)
        self.main_container.pack(fill=tk.BOTH, expand=True, padx=20)

        self.canvas = tk.Canvas(self.main_container, bg=COLOR_BG, highlightthickness=0)
        self.scroll_y = tk.Scrollbar(self.main_container, orient="vertical", command=self.canvas.yview)
        
        self.frame_galeria = tk.Frame(self.canvas, bg=COLOR_BG)
        self.frame_galeria.bind("<Configure>", self.on_frame_configure)
        self.canvas_window = self.canvas.create_window((0, 0), window=self.frame_galeria, anchor="nw")
        
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.scroll_y.set)
        
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scroll_y.pack(side=tk.RIGHT, fill=tk.Y)

        # --- ÁREA DE RESULTADOS ---
        self.footer = tk.Frame(root, bg=COLOR_CARD, pady=20, padx=30)
        self.footer.pack(fill=tk.X, side=tk.BOTTOM)
        
        tk.Label(self.footer, text="FRASE RESULTANTE:", 
                 font=("Poppins", 10, "bold"), fg=COLOR_ACCENT, bg=COLOR_CARD).pack(anchor="w")
        
        self.txt_resultado = scrolledtext.ScrolledText(self.footer, height=3, 
                                                      font=("Consolas", 20, "bold"), 
                                                      bg="#0f172a", fg=COLOR_ACCENT, 
                                                      insertbackground="white", bd=0, padx=15, pady=15)
        self.txt_resultado.pack(fill=tk.X, pady=10)

        self.cargar_galeria()

    def on_frame_configure(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def on_canvas_configure(self, event):
        """Asegura que el frame interno use todo el ancho del canvas"""
        canvas_width = event.width
        self.canvas.itemconfig(self.canvas_window, width=canvas_width)

    def actualizar_numeros_orden(self):
        for ruta, label in self.labels_orden.items():
            label.config(text="")
        for idx, ruta in enumerate(self.orden_seleccion):
            if ruta in self.labels_orden:
                self.labels_orden[ruta].config(text=f"ORDEN: {idx + 1}", fg=COLOR_ORDER)

    def gestionar_seleccion(self, ruta, var):
        if var.get() == 1:
            if ruta not in self.orden_seleccion:
                self.orden_seleccion.append(ruta)
        else:
            if ruta in self.orden_seleccion:
                self.orden_seleccion.remove(ruta)
        self.actualizar_numeros_orden()

    def narrar_texto(self, texto):
        if not voice_available: return
        try:
            engine = pyttsx3.init()
            voices = engine.getProperty('voices')
            for v in voices:
                if "spanish" in v.name.lower():
                    engine.setProperty('voice', v.id)
                    break
            engine.setProperty('rate', 117)
            engine.say(texto)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"Error al narrar: {e}")

    def procesar_imagen(self, ruta):
        if not modelo: 
            return "ERROR"

        img = cv2.imread(ruta)
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # binarización
        _, thresh = cv2.threshold(gris, 20, 255, cv2.THRESH_BINARY)

        # eliminar ruido pequeño
        kernel = np.ones((5,5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contornos = sorted(contornos, key=lambda c: cv2.boundingRect(c)[0])

        palabra = ""

        for c in contornos:

            area = cv2.contourArea(c)

            # ignorar puntos o líneas pequeñas
            if area < 500:
                continue

            x, y, w, h = cv2.boundingRect(c)

            # ignorar formas muy pequeñas
            if w < 20 or h < 20:
                continue

            recorte = thresh[y:y+h, x:x+w]

            pad = 25
            size = max(w, h) + pad
            lienzo = np.zeros((size, size), dtype="uint8")

            lienzo[(size-h)//2:(size-h)//2+h, (size-w)//2:(size-w)//2+w] = recorte

            final = cv2.resize(lienzo, (IMG_SIZE, IMG_SIZE))
            final = final.reshape(1, IMG_SIZE, IMG_SIZE, 1).astype("float32") / 255.0

            pred = modelo.predict(final, verbose=0)
            palabra += CLASES[np.argmax(pred)]

        return palabra

    def cargar_galeria(self):
        for w in self.frame_galeria.winfo_children(): w.destroy()
        self.seleccionados = {}
        self.orden_seleccion = []
        self.labels_orden = {}
        
        # DEFINIMOS EL NÚMERO DE COLUMNAS 
        COLS = 6
        for c in range(COLS):
            self.frame_galeria.columnconfigure(c, weight=1)

        archivos = [f for f in os.listdir(PATH_CAPTURAS) if f.lower().endswith(('.png', '.jpg'))]
        archivos.sort()

        if not archivos:
            tk.Label(self.frame_galeria, text="No hay capturas disponibles...", 
                     fg=COLOR_SECONDARY, bg=COLOR_BG, font=("Lato", 14)).pack(pady=150)
            return

        for i, arc in enumerate(archivos):
            ruta = os.path.join(PATH_CAPTURAS, arc)
            
            # Tarjeta que ocupa su celda de la grilla
            card = tk.Frame(self.frame_galeria, bg=COLOR_CARD, bd=0, padx=15, pady=15)
            card.grid(row=i//COLS, column=i%COLS, padx=10, pady=10, sticky="nsew")
            
            try:
                raw_img = Image.open(ruta)
                # Tamaño intermedio para que quepan 3 por fila
                raw_img.thumbnail((450, 300), Image.Resampling.LANCZOS)
                img_tk = ImageTk.PhotoImage(raw_img)
                
                lbl_img = tk.Label(card, image=img_tk, bg=COLOR_CARD)
                lbl_img.image = img_tk
                lbl_img.pack(pady=5, expand=True)
                
                lbl_orden = tk.Label(card, text="", font=("Poppins", 11, "bold"), bg=COLOR_CARD, fg=COLOR_ORDER)
                lbl_orden.pack()
                self.labels_orden[ruta] = lbl_orden
                
                var = tk.IntVar()
                self.seleccionados[ruta] = var
                
                cb = tk.Checkbutton(card, text=f"  Captura: {arc}", variable=var, 
                               bg=COLOR_CARD, fg=COLOR_TEXT, selectcolor=COLOR_BG,
                               font=("Lato", 10, "bold"), activebackground=COLOR_CARD,
                               command=lambda r=ruta, v=var: self.gestionar_seleccion(r, v),
                               cursor="hand2")
                cb.pack(pady=5)
            except: continue

    def generar_frase(self):
        if not self.orden_seleccion:
            messagebox.showwarning("Alerta", "Selecciona las capturas en el orden deseado.")
            return

        self.txt_resultado.delete(1.0, tk.END)
        self.txt_resultado.insert(tk.END, "> Decodificando secuencia...\n")
        self.root.update()

        frase_final = []
        for r in self.orden_seleccion:
            word = self.procesar_imagen(r)
            if word: frase_final.append(word)
        
        resultado = " ".join(frase_final)
        self.txt_resultado.delete(1.0, tk.END)
        self.txt_resultado.insert(tk.END, resultado)

        if resultado and voice_available:
            threading.Thread(target=self.narrar_texto, args=(resultado,), daemon=True).start()

if __name__ == "__main__":
    root = tk.Tk()
    app = ModernOCRApp(root)
    root.mainloop()