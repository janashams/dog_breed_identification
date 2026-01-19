
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
from tensorflow import keras
import numpy as np
import json
import os

class DogBreedClassifier:
    def __init__(self, root):
        self.root = root
        self.root.title("🐕 Dog Breed Identifier")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f8ff')
        
        # Load model
        self.model = None
        self.class_labels = None
        self.load_model()
        
        # Create UI
        self.create_widgets()
    
    def load_model(self):
        try:
            self.model = keras.models.load_model('dog_breed_classifier.keras')
            with open('class_labels.json', 'r') as f:
                self.class_labels = json.load(f)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
    
    def create_widgets(self):
        # Title
        title_frame = tk.Frame(self.root, bg='#1E88E5', pady=20)
        title_frame.pack(fill='x')
        
        title_label = tk.Label(
            title_frame, 
            text="🐕 Dog Breed Identifier", 
            font=('Helvetica', 24, 'bold'),
            fg='white',
            bg='#1E88E5'
        )
        title_label.pack()
        
        # Main content frame
        main_frame = tk.Frame(self.root, bg='#f0f8ff', pady=20)
        main_frame.pack(fill='both', expand=True)
        
        # Left frame for image
        left_frame = tk.Frame(main_frame, bg='#f0f8ff')
        left_frame.pack(side='left', padx=20, fill='both', expand=True)
        
        # Image display
        self.image_label = tk.Label(
            left_frame, 
            text="No image selected",
            bg='white',
            width=40,
            height=15,
            relief='solid',
            borderwidth=2
        )
        self.image_label.pack(pady=10)
        
        # Upload button
        upload_btn = tk.Button(
            left_frame,
            text="📁 Upload Image",
            font=('Helvetica', 12),
            bg='#1E88E5',
            fg='white',
            padx=20,
            pady=10,
            command=self.upload_image
        )
        upload_btn.pack(pady=10)
        
        # Right frame for results
        right_frame = tk.Frame(main_frame, bg='#f0f8ff')
        right_frame.pack(side='right', padx=20, fill='both', expand=True)
        
        results_label = tk.Label(
            right_frame,
            text="Predictions",
            font=('Helvetica', 16, 'bold'),
            bg='#f0f8ff'
        )
        results_label.pack(pady=10)
        
        # Results text
        self.results_text = tk.Text(
            right_frame,
            width=35,
            height=15,
            font=('Helvetica', 11),
            bg='white',
            relief='solid',
            borderwidth=2
        )
        self.results_text.pack(pady=10)
        
        # Predict button
        predict_btn = tk.Button(
            right_frame,
            text="🔍 Identify Breed",
            font=('Helvetica', 12),
            bg='#4CAF50',
            fg='white',
            padx=20,
            pady=10,
            command=self.predict
        )
        predict_btn.pack(pady=10)
        
        # Store image path
        self.image_path = None
    
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.image_path = file_path
            
            # Display image
            img = Image.open(file_path)
            img = img.resize((300, 250), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            self.image_label.configure(image=photo, text="")
            self.image_label.image = photo
    
    def preprocess_image(self, image_path):
        img = Image.open(image_path)
        img = img.resize((224, 224))
        img_array = np.array(img)
        if img_array.shape[-1] == 4:
            img_array = img_array[:, :, :3]
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    
    def predict(self):
        if self.image_path is None:
            messagebox.showwarning("Warning", "Please upload an image first!")
            return
        
        if self.model is None:
            messagebox.showerror("Error", "Model not loaded!")
            return
        
        # Preprocess and predict
        img_array = self.preprocess_image(self.image_path)
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # Get top 5 predictions
        top_indices = predictions.argsort()[-5:][::-1]
        
        # Display results
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "Top 5 Predictions:\n")
        self.results_text.insert(tk.END, "=" * 30 + "\n\n")
        
        for i, idx in enumerate(top_indices):
            breed = self.class_labels[str(idx)].replace('_', ' ').title()
            confidence = predictions[idx] * 100
            
            if i == 0:
                self.results_text.insert(tk.END, f"🥇 {breed}\n")
                self.results_text.insert(tk.END, f"   Confidence: {confidence:.1f}%\n\n")
            else:
                self.results_text.insert(tk.END, f"{i+1}. {breed}: {confidence:.1f}%\n")

def main():
    root = tk.Tk()
    app = DogBreedClassifier(root)
    root.mainloop()

if __name__ == "__main__":
    main()
