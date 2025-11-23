import streamlit as st
import joblib
import numpy as np
from wordcloud import WordCloud
from fpdf import FPDF
import io
from PIL import Image

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Dream Analyzer",
    page_icon="🌙",
    layout="centered"
)

st.title("🌙 Premium Dream Analyzer")

# ---------------- LOAD MODELS ----------------
emotion_model = joblib.load("model.pkl")
emotion_tfidf = joblib.load("tfidf.pkl")
emotion_classes = joblib.load("classes.pkl")

theme_model = joblib.load("model_theme.pkl")
theme_tfidf = joblib.load("tfidf_theme.pkl")
theme_classes = joblib.load("theme_classes.pkl")

# ---------------- NIGHTMARE KEYWORDS ----------------
scary_keywords = [
    "ghost","blood","demon","kill","knife","death","trap","monster",
    "haunted","fear","scared","chased","scream","nightmare","dark"
]

# ---------------- SUGGESTIONS ----------------
suggestions = {
    "Anxiety": "Try deep breathing before bed. Write down thoughts.",
    "Fear": "Nightmares often reflect stress — grounding helps.",
    "Calm": "This dream suggests emotional balance.",
    "Joy": "Positive dreams show mental clarity.",
    "Sadness": "Talking to a loved one helps emotional healing.",
    "Anger": "Reflect on unresolved frustration. Meditation helps."
}

# ---------------- PDF GENERATOR ----------------
def generate_pdf(text, emotion, theme):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=14)

    pdf.cell(200, 10, txt="Dream Analysis Report", ln=True, align="C")
    pdf.ln(10)
    pdf.multi_cell(0, 10, f"Dream Text:\n{text}")
    pdf.ln(5)
    pdf.cell(200, 10, txt=f"Predicted Emotion: {emotion}", ln=True)
    pdf.cell(200, 10, txt=f"Predicted Theme: {theme}", ln=True)

    return pdf.output(dest='S').encode('latin1')

# ---------------- APP UI ----------------
st.subheader("Describe your dream below:")
text = st.text_area("Your dream description:")

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please type something!")
    else:
        # ---------- Emotion Prediction ----------
        vec = emotion_tfidf.transform([text])
        pred_emotion = emotion_model.predict(vec)[0]
        probs = emotion_model.predict_proba(vec)[0]

        # ---------- NIGHTMARE BOOST ----------
        if any(word in text.lower() for word in scary_keywords):
            pred_emotion = "Anxiety"

        # ---------- Theme Prediction ----------
        vec_theme = theme_tfidf.transform([text])
        pred_theme = theme_model.predict(vec_theme)[0]

        # ---------- TOP‑3 EMOTIONS ----------
        top3_idx = probs.argsort()[::-1][:3]
        top3_labels = [emotion_classes[i] for i in top3_idx]
        top3_probs = [probs[i] for i in top3_idx]

        # ---------- OUTPUT ----------
        st.success(f"🌙 **Primary Emotion:** {pred_emotion}")
        st.info(f"🎭 **Dream Theme:** {pred_theme}")

        # ---------- BAR CHART ----------
        st.subheader("📊 Emotion Probabilities:")
        st.bar_chart({label: top3_probs[i] for i, label in enumerate(top3_labels)})

        # ---------- SUGGESTION ----------
        if pred_emotion in suggestions:
            st.warning(f"💡 Suggestion: {suggestions[pred_emotion]}")

        # ---------- WORD CLOUD ----------
        st.subheader("☁ Word Cloud")
        wc = WordCloud(width=600, height=400, background_color="black").generate(text)
        img = wc.to_image()
        st.image(img)

        # ---------- PDF DOWNLOAD ----------
        st.subheader("📥 Download Your Dream Report")
        pdf_data = generate_pdf(text, pred_emotion, pred_theme)
        st.download_button(
            label="Download PDF",
            data=pdf_data,
            file_name="dream_report.pdf",
            mime="application/pdf"
        )

