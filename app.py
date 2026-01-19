
import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import json

# Page configuration
st.set_page_config(
    page_title="Dog Breed Identifier",
    page_icon="🐕",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f8ff;
        padding: 20px;
        border-radius: 10px;
        border: 2px solid #1E88E5;
    }
    .confidence-high { color: #4CAF50; }
    .confidence-medium { color: #FF9800; }
    .confidence-low { color: #f44336; }
</style>
""", unsafe_allow_html=True)

# Load model and class labels
@st.cache_resource
def load_model():
    model = keras.models.load_model('dog_breed_classifier.keras')
    with open('class_labels.json', 'r') as f:
        class_labels = json.load(f)
    return model, class_labels

# Preprocess image
def preprocess_image(image, target_size=(224, 224)):
    img = image.resize(target_size)
    img_array = np.array(img)
    if img_array.shape[-1] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Main app
def main():
    st.markdown('<h1 class="main-header">🐕 Dog Breed Identifier</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    st.write("Upload an image of a dog to identify its breed!")
    
    # Load model
    try:
        model, class_labels = load_model()
        st.success("✓ Model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please ensure 'dog_breed_classifier.keras' and 'class_labels.json' are in the same directory.")
        return
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image...", 
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of a dog"
    )
    
    if uploaded_file is not None:
        # Display image
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Make prediction
        with st.spinner("Analyzing image..."):
            img_array = preprocess_image(image)
            predictions = model.predict(img_array, verbose=0)[0]
            
            # Get top 5 predictions
            top_indices = predictions.argsort()[-5:][::-1]
        
        with col2:
            st.markdown("### 🎯 Predictions")
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            
            for i, idx in enumerate(top_indices):
                breed = class_labels[str(idx)].replace('_', ' ').title()
                confidence = predictions[idx] * 100
                
                # Color based on confidence
                if confidence > 50:
                    color_class = "confidence-high"
                elif confidence > 20:
                    color_class = "confidence-medium"
                else:
                    color_class = "confidence-low"
                
                if i == 0:
                    st.markdown(f"**🥇 {breed}**")
                    st.progress(confidence/100)
                    st.markdown(f'<p class="{color_class}">Confidence: {confidence:.1f}%</p>', 
                               unsafe_allow_html=True)
                else:
                    st.markdown(f"{i+1}. {breed}: {confidence:.1f}%")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Additional info
        st.markdown("---")
        st.markdown("### 📊 Confidence Distribution")
        
        # Bar chart of top predictions
        import plotly.express as px
        top_breeds = [class_labels[str(idx)].replace('_', ' ').title() for idx in top_indices]
        top_confidences = [predictions[idx] * 100 for idx in top_indices]
        
        fig = px.bar(
            x=top_confidences, 
            y=top_breeds, 
            orientation='h',
            labels={'x': 'Confidence (%)', 'y': 'Breed'},
            color=top_confidences,
            color_continuous_scale='Blues'
        )
        fig.update_layout(showlegend=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <p>🐕 Dog Breed Identification using Deep Learning</p>
        <p>Built with TensorFlow & Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
