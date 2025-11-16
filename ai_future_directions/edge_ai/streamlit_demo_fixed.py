import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# Page config
st.set_page_config(page_title="Waste Classification Demo", page_icon="♻️")

st.title("♻️ Edge AI Waste Classification Demo")
st.markdown("Upload an image of waste to classify it as Organic or Recyclable using our TensorFlow Lite model.")

# Load TFLite model
@st.cache_resource
def load_model():
    try:
        interpreter = tf.lite.Interpreter(model_path='waste_classifier.tflite')
        interpreter.allocate_tensors()
        return interpreter
    except FileNotFoundError:
        return None

interpreter = load_model()
model_loaded = interpreter is not None

# Get input/output details only if model is loaded
if model_loaded:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
else:
    input_details = None
    output_details = None

# Class names
class_names = ['Organic', 'Recyclable']

def preprocess_image(image):
    """Preprocess image for model input"""
    # Convert PIL to numpy array
    img_array = np.array(image)

    # Convert RGB to BGR if needed (PIL is RGB, OpenCV expects BGR)
    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Resize to model input size
    img_array = cv2.resize(img_array, (224, 224))

    # Convert back to RGB
    img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

    # Normalize
    img_array = img_array.astype(np.float32) / 255.0

    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

def predict(image):
    """Run inference on the image"""
    if not model_loaded:
        return None, None

    processed_image = preprocess_image(image)

    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], processed_image)

    # Run inference
    interpreter.invoke()

    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])

    # Get prediction
    predicted_class_idx = np.argmax(output[0])
    confidence = output[0][predicted_class_idx]

    return class_names[predicted_class_idx], confidence

# Model status
if model_loaded:
    st.success("✅ Model loaded successfully!")
else:
    st.warning("⚠️ Model not found. Please run the training notebook first to generate 'waste_classifier.tflite'.")
    st.info("To train the model: Open `edge_ai_prototype_updated.ipynb` in Jupyter and run all cells.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Make prediction
    if st.button("Classify Waste", disabled=not model_loaded):
        if not model_loaded:
            st.error("Model not loaded. Please train the model first.")
        else:
            with st.spinner("Classifying..."):
                prediction, confidence = predict(image)

            if prediction is not None:
                # Display results
                st.success(f"**Prediction: {prediction}**")
                st.info(f"**Confidence: {confidence:.2%}**")

                # Color coding
                if prediction == "Recyclable":
                    st.markdown("✅ **This item can be recycled!**")
                else:
                    st.markdown("🌱 **This is organic waste - compost it!**")
            else:
                st.error("Classification failed.")

# Instructions
st.markdown("---")
st.subheader("How to Use:")
st.markdown("""
1. Run the `edge_ai_prototype_updated.ipynb` notebook to train and convert the model
2. The `waste_classifier.tflite` file should be in the same directory as this script
3. Upload an image of waste (food scraps, plastic, paper, etc.)
4. Click "Classify Waste" to see the prediction
""")

st.subheader("About Edge AI:")
st.markdown("""
This demo showcases Edge AI capabilities:
- **Low Latency**: Processing happens locally without internet
- **Privacy**: No data sent to cloud servers
- **Offline Operation**: Works without network connectivity
- **Real-time**: Fast inference suitable for mobile/Raspberry Pi deployment
""")

# Model info
st.markdown("---")
st.subheader("Model Information:")
col1, col2 = st.columns(2)
with col1:
    st.metric("Input Size", "224x224x3")
with col2:
    st.metric("Classes", "2 (Organic/Recyclable)")

st.markdown("**Model Architecture:** CNN with Conv2D, MaxPooling, Dense layers")
st.markdown("**Framework:** TensorFlow Lite (converted from Keras)")