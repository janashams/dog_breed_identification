
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import json
import io
import base64

app = Flask(__name__)
CORS(app)

# Load model and labels
model = keras.models.load_model('dog_breed_classifier.keras')
with open('class_labels.json', 'r') as f:
    class_labels = json.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get image from request
        data = request.json
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        # Process image
        img = Image.open(io.BytesIO(image_bytes))
        img = img.resize((224, 224))
        img_array = np.array(img)
        if img_array.shape[-1] == 4:
            img_array = img_array[:, :, :3]
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)[0]
        top_indices = predictions.argsort()[-5:][::-1]
        
        results = []
        for idx in top_indices:
            results.append({
                'breed': class_labels[str(idx)].replace('_', ' ').title(),
                'confidence': float(predictions[idx] * 100)
            })
        
        return jsonify({'success': True, 'predictions': results})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
