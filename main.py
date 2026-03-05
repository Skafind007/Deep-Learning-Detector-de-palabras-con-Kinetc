import tkinter as tk
import subprocess
import sys

COLOR_BG = "#0f172a"
COLOR_CARD = "#1e293b"
COLOR_ACCENT = "#10b981"
COLOR_TEXT = "#f8fafc"

class MenuPrincipal:

    def __init__(self, root):

        self.root = root
        self.root.title("Proyecto 1")
        self.root.geometry("900x500")
        self.root.configure(bg=COLOR_BG)

        contenedor = tk.Frame(root, bg=COLOR_BG)
        contenedor.pack(expand=True)

        titulo = tk.Label(
            contenedor,
            text="Trabajo Final - Reconocimiento de Palabras",
            font=("Poppins", 26, "bold"),
            fg=COLOR_ACCENT,
            bg=COLOR_BG
        )
        titulo.pack(pady=40)

        btn_style = {
            "font": ("Poppins", 14, "bold"),
            "width": 25,
            "height": 2,
            "bd": 0,
            "cursor": "hand2"
        }

        btn1 = tk.Button(
            contenedor,
            text=" Camara de Kinect",
            bg="#3b82f6",
            fg="white",
            command=self.abrir_caligrafia,
            **btn_style
        )
        btn1.pack(pady=20)

        btn2 = tk.Button(
            contenedor,
            text=" Reconocimiento de Palabras",
            bg=COLOR_ACCENT,
            fg="black",
            command=self.abrir_ocr,
            **btn_style
        )
        btn2.pack(pady=20)

    def abrir_caligrafia(self):
        subprocess.Popen([sys.executable, "Interfaz_Kinet.py"])

    def abrir_ocr(self):
        subprocess.Popen([sys.executable, "Interfaz_Prediccion.py"])


if __name__ == "__main__":

    root = tk.Tk()
    app = MenuPrincipal(root)
    root.mainloop()