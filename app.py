import streamlit as st
import pickle
import docx
from pypdf import PdfReader
import re

# -------------------------------
# Load Pre-trained Models
# -------------------------------
svc_model = pickle.load(open('svm.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))
le = pickle.load(open('encoder.pkl', 'rb'))

# -------------------------------
# Text Cleaning
# -------------------------------
def cleanResume(txt):
    cleanText = re.sub(r'http\S+\s', ' ', txt)
    cleanText = re.sub(r'RT|cc', ' ', cleanText)
    cleanText = re.sub(r'#\S+\s', ' ', cleanText)
    cleanText = re.sub(r'@\S+', '  ', cleanText)
    cleanText = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText)
    return cleanText

# -------------------------------
# Text Extraction
# -------------------------------
def extract_text_from_pdf(file):
    reader = PdfReader(file)
    return ''.join(page.extract_text() or '' for page in reader.pages)

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join(p.text for p in doc.paragraphs)

def extract_text_from_txt(file):
    try:
        return file.read().decode('utf-8')
    except UnicodeDecodeError:
        return file.read().decode('latin-1')

def handle_file_upload(uploaded_file):
    ext = uploaded_file.name.split('.')[-1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(uploaded_file)
    elif ext == 'docx':
        return extract_text_from_docx(uploaded_file)
    elif ext == 'txt':
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file type")

# -------------------------------
# Prediction
# -------------------------------
def pred(input_resume):
    cleaned = cleanResume(input_resume)
    vec = tfidf.transform([cleaned]).toarray()
    category = svc_model.predict(vec)
    return le.inverse_transform(category)[0]

def predict_top_two(text):
    text = cleanResume(text)
    vec = tfidf.transform([text])
    probs = svc_model.predict_proba(vec)[0]
    top2_idx = probs.argsort()[-2:][::-1]
    labels = le.inverse_transform(top2_idx)
    return list(zip(labels, probs[top2_idx]))

# -------------------------------
# Streamlit UI
# -------------------------------
def main():
    st.set_page_config(page_title="📄 Resume Category Prediction", page_icon="🎯", layout="wide")

    # 🌈 Custom Dark Theme + Animation
    st.markdown("""
        <style>
        body {
            background: linear-gradient(135deg, #0f2027 0%, #203a43 40%, #2c5364 100%);
            color: white;
            font-family: 'Poppins', sans-serif;
        }
        header {visibility: hidden;}
        .block-container {
            padding-top: 0rem !important;
            padding-left: 3rem;
            padding-right: 3rem;
        }
        .main {
            background: rgba(15, 15, 15, 0.8);
            border-radius: 16px;
            padding: 35px 55px;
            box-shadow: 0 0 20px rgba(0, 255, 255, 0.15);
            margin-top: 0px;
            animation: fadeIn 1s ease-in-out;
        }
        @keyframes fadeIn {
            from {opacity: 0; transform: translateY(10px);}
            to {opacity: 1; transform: translateY(0);}
        }
        h1 {
            text-align: center;
            color: #00e6ff;
            font-weight: 700;
            letter-spacing: 1px;
            margin-bottom: 10px;
        }
        h3 {
            text-align: center;
            color: #b0c7cf;
            font-weight: 400;
        }
        hr {
            border: 1px solid rgba(0,255,255,0.2);
            margin: 20px 0;
        }
        .section {
            margin-top: 30px;
            margin-bottom: 20px;
        }
        /* Upload Box Styling */
        div[data-testid="stFileUploader"] {
            background: rgba(255,255,255,0.08);
            border: 2px dashed #00e6ff;
            border-radius: 12px;
            padding: 25px;
            transition: all 0.3s ease;
        }
        div[data-testid="stFileUploader"]:hover {
            background: rgba(0,230,255,0.1);
            box-shadow: 0 0 15px rgba(0,230,255,0.3);
        }
        /* Metrics */
        div[data-testid="metric-container"] {
            background: rgba(20,20,20,0.7);
            border-radius: 12px;
            padding: 18px;
            box-shadow: 0 4px 15px rgba(0,255,255,0.2);
        }
        /* Buttons */
        .stButton>button {
            background: linear-gradient(90deg, #00e6ff, #0077ff);
            color: white;
            font-weight: 600;
            border-radius: 10px;
            padding: 0.6em 1.2em;
            border: none;
            transition: 0.3s ease;
        }
        .stButton>button:hover {
            transform: scale(1.05);
            box-shadow: 0 0 15px #00e6ff;
        }
        textarea {
            background: rgba(30,30,30,0.8) !important;
            color: #eee !important;
            border-radius: 10px !important;
            border: 1px solid rgba(0,255,255,0.2);
        }
        </style>
    """, unsafe_allow_html=True)

    # -------------------------------
    # Header
    # -------------------------------
    st.markdown("<div class='main'>", unsafe_allow_html=True)
    st.title("📄 Resume Category Prediction")
    st.markdown("<h3>Upload your resume and discover the most suitable career path 🧠</h3>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

    # -------------------------------
    # Upload + Prediction
    # -------------------------------
    uploaded_file = st.file_uploader("📁 Browse or Drag & Drop Resume Here", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        try:
            with st.spinner("🔍 Extracting and analyzing your resume..."):
                resume_text = handle_file_upload(uploaded_file)

            st.success("✅ Text successfully extracted!")

            if st.checkbox("📜 Show Extracted Text"):
                st.text_area("Extracted Resume Text", resume_text, height=250)

            st.markdown("<div class='section'></div>", unsafe_allow_html=True)

            # Main Prediction
            st.markdown("## 🎯 Predicted Primary Category")
            category = pred(resume_text)
            st.markdown(f"<h2 style='text-align:center; color:#00e6ff;'>✅ {category}</h2>", unsafe_allow_html=True)

            st.markdown("<div class='section'></div>", unsafe_allow_html=True)

            # Top Two Predictions
            st.markdown("## 🧭 Top 2 Most Probable Categories")

            top_two = predict_top_two(resume_text)

            col1, col2 = st.columns(2)
            with col1:
                st.metric(
                    label=f"🏆 {top_two[0][0]}",
                    value=f"{top_two[0][1] * 100:.2f}%",
                )
            with col2:
                st.metric(
                    label=f"🥈 {top_two[1][0]}",
                    value=f"{top_two[1][1] * 100:.2f}%",
                )

            st.balloons()

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------------
# Run App
# -------------------------------
if __name__ == "__main__":
    main()
