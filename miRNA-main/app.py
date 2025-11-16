import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from docx import Document
from io import BytesIO
import datetime

# Load model
model = load_model("C:/Users/LENOVO/OneDrive/Desktop/Arthritis_Project/models/arthritis_mirna_model.h5")

# Mapping and padding setup
char_to_int = {'A': 1, 'C': 2, 'G': 3, 'U': 4,'T':5}
max_len = 150



# Load the saved tokenizer
with open("C:/Users/LENOVO/OneDrive/Desktop/Arthritis_Project/models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

def get_kmers(sequence, k=5):
    return ' '.join([sequence[i:i+k] for i in range(len(sequence) - k + 1)])

def encode_sequence(seq):
    #seq = seq.upper().replace("U", "T")  # Match training input format
    if len(seq) < 5:
        return None  # Can't generate any 5-mers
    kmers = get_kmers(seq, k=5)
    seqs = tokenizer.texts_to_sequences([kmers])
    padded = pad_sequences(seqs, maxlen=80, padding='post')
    return padded

def predict_arthritis(sequence):
    padded = encode_sequence(sequence)
    if padded is None:
        return None, None  # Handle too short input
    prediction = model.predict(padded, verbose=0)[0]
    predicted_class = np.argmax(prediction)
    confidence = prediction[predicted_class]
    return predicted_class, confidence

def generate_docx_report(name, gender, blood_group, location, sequence, status, confidence):
    doc = Document()
    doc.add_heading("Arthritis Detection using miRNA sequences", 0)

    doc.add_paragraph(f"Name: {name}")
    doc.add_paragraph(f"Date: {datetime.date.today()}")
    doc.add_paragraph(f"Gender: {gender}")
    doc.add_paragraph(f"Blood Group: {blood_group}")
    doc.add_paragraph(f"Location: {location}")
    doc.add_paragraph(f"miRNA Sequence: {sequence}")
    doc.add_paragraph(f"Arthritis status: {status}")
    doc.add_paragraph(f"Confidence: {confidence:.2f}")

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer

# Streamlit page config
st.set_page_config(page_title="Arthritis Prediction from miRNA", layout="centered")

# Custom background and styling
st.markdown("""
    <style>
        .stApp {
            background-image: url("https://ssbhealthcare.com/wp-content/uploads/2023/02/Untitled-1.png");
            background-size: cover;
            background-attachment: fixed;
        }
        .stTextInput > label, .stSelectbox > label {
            font-size: 22px !important;
            color: white;
            font-weight: bold;
        }
        h1 {
            font-size: 40px !important;
            color: red;
        }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1>Arthritis Prediction using miRNA Sequences</h1>", unsafe_allow_html=True)

# User Inputs
name = st.text_input("Patient Name")
gender = st.selectbox("Gender", ["", "Male", "Female", "Other"])
blood_group = st.selectbox("Blood Group", ["", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"])
location = st.text_input("Location")
user_input = st.text_input("Enter miRNA Sequence (70–150 nucleotides):")

# Prediction
if st.button("Predict"):
    if not user_input or not name or not gender or not blood_group or not location:
        st.error("Please fill in all fields.")
    elif any(c.upper() not in "ACGUT" for c in user_input):
        st.error("Invalid characters in miRNA sequence.")
    elif len(user_input) < 5:
        st.error("Sequence too short. Minimum length is 5 nucleotides for 5-mer encoding.")
    elif len(user_input) > max_len:
        st.error(f"Sequence too long. Maximum allowed is {max_len} nucleotides.")
    else:
        predicted_class, confidence = predict_arthritis(user_input)
        status = "Arthritis Detected" if predicted_class == 1 else "No Arthritis"
        st.success(f"🧬 Predicted: **{status}** (Confidence: {confidence:.2f})")

        # Generate .docx report
        report = generate_docx_report(name, gender, blood_group, location, user_input, status, confidence)

        # Download button
        st.download_button(
            label="📄 Download Detailed Prediction Report (.docx)",
            data=report,
            file_name="arthritis_prediction_report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
