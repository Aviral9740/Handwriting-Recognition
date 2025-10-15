import tkinter as tk
from tkinter import messagebox
from PIL import ImageGrab, Image
import numpy as np
import tensorflow as tf

# -------------------------------
# Initialize GUI and Load Model
# -------------------------------
def initialize():
    top = tk.Tk()
    top.geometry("300x350")
    top.title("HCR - Handwritten Character Recognition")
    model = tf.keras.models.load_model("my_model.keras")  # your trained model
    return top, model

# -------------------------------
# Label Decoding (0–9, A–Z)
# -------------------------------
def decode(num):
    if num < 10:
        return str(num)
    else:
        return chr(num - 10 + ord('A'))

# -------------------------------
# Clear Canvas
# -------------------------------
def clear():
    canvas.delete("all")

# -------------------------------
# Predict Function
# -------------------------------
def predict():
    # Step 1: Get coordinates of canvas
    x = top.winfo_rootx() + canvas.winfo_x()
    y = top.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()

    # Step 2: Capture the canvas area
    img = ImageGrab.grab().crop((x, y, x1, y1))

    # Step 3: Preprocess image
    img = img.convert('L')           # convert to grayscale
    img = img.resize((28, 28))       # resize to match model input
    img = np.array(img)

    img = 255 - img                  # invert colors (white background)
    img = img / 255.0                # normalize
    img = img.reshape(1, 28, 28, 1)  # reshape for CNN

    # Step 4: Predict using the model
    prediction = model.predict(img)
    predicted_class = np.argmax(prediction)
    label = decode(predicted_class)

    # Step 5: Show result
    messagebox.showinfo("Prediction", f"It's a {label}")

# -------------------------------
# Drawing Functionality
# -------------------------------
def draw(event):
    x, y = event.x, event.y
    r = 8  # brush radius
    canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")

# -------------------------------
# Main App Setup
# -------------------------------
top, model = initialize()

# Canvas
canvas = tk.Canvas(top, width=280, height=280, bg="black")
canvas.pack(pady=10)
canvas.bind("<B1-Motion>", draw)

# Buttons
btn_frame = tk.Frame(top)
btn_frame.pack()

tk.Button(btn_frame, text="Clear", command=clear).grid(row=0, column=0, padx=10)
tk.Button(btn_frame, text="Predict", command=predict).grid(row=0, column=1, padx=10)

# Run the GUI
top.mainloop()
