import streamlit as st
import pandas as pd
import joblib
from deepface import DeepFace
import cv2


# Load models and songs

text_model = joblib.load(r"C:\Users\HP\text_emotion_lr_model.pkl")
vectorizer = joblib.load(r"C:\Users\HP\tfidf_vectorizer.pkl")
label_encoder = joblib.load(r"C:\Users\HP\label_encoder.pkl")
songs_df = pd.read_csv(r"C:\Users\HP\OneDrive\Documents\songs.csv")


# Emotion → Valence/Arousal
emotion_map = {
    "happy": (0.6, 0.7),
    "sad": (-0.5, -0.3),
    "angry": (-0.6, 0.6),
    "neutral": (0.0, 0.0),
    "relaxed": (0.4, -0.6)
}


# Recommend top 3 songs

def recommend_songs(valence, arousal, top_n=3):
    distances = ((songs_df['valence'] - valence)**2 + (songs_df['arousal'] - arousal)**2)**0.5
    return songs_df.iloc[distances.argsort()[:top_n]]


# Combine valence/arousal

def combine_val_ar(text_val, text_ar, face_val, face_ar):
    return (text_val + face_val)/2, (text_ar + face_ar)/2


# Predict emotions and recommend

def predict_and_recommend(text_input, image_path):
    # Face emotion
    try:
        face_result = DeepFace.analyze(img_path=image_path, actions=["emotion"], enforce_detection=True)
        face_emotion = face_result[0]["dominant_emotion"].lower() if isinstance(face_result, list) else face_result["dominant_emotion"].lower()
        face_val, face_ar = emotion_map.get(face_emotion, (0.0, 0.0))
    except:
        face_emotion = "neutral"
        face_val, face_ar = 0.0, 0.0

    # Text emotion
    text_features = vectorizer.transform([text_input])
    text_pred = text_model.predict(text_features)[0]
    text_emotion = label_encoder.inverse_transform([text_pred])[0].lower()

    # Map "joy" → "happy"
    if text_emotion == "joy":
        text_emotion = "happy"

    text_val, text_ar = emotion_map.get(text_emotion, (0.0, 0.0))

    # Combine
    final_val, final_ar = combine_val_ar(text_val, text_ar, face_val, face_ar)

    # Decide final emotion
    if text_emotion == face_emotion:
        final_emotion = text_emotion
    else:
        if final_val > 0.3 and final_ar > 0.3:
            final_emotion = "happy"
        elif final_val < -0.3 and final_ar < 0:
            final_emotion = "sad"
        elif final_val < 0 and final_ar > 0.3:
            final_emotion = "angry"
        elif final_val > 0 and final_ar < 0:
            final_emotion = "relaxed"
        else:
            final_emotion = "neutral"

    # Get top songs
    top_songs = recommend_songs(final_val, final_ar)
    return face_emotion, text_emotion, final_emotion, top_songs


# Streamlit layout

st.markdown(
    "<h1 style='text-align:center; color:#4B0082; font-family:sans-serif;'>🎵 EMOTIFY</h1>"
    "<p style='text-align:center; color:#6A5ACD; font-family:sans-serif;'>Upload your face image and type your mood to get top song recommendations!</p>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader("Upload your face image", type=["jpg", "jpeg", "png"])
text_input = st.text_input("How are you feeling now? (e.g., happy, sad, angry)")

if st.button("Get Recommendations") and uploaded_file and text_input:
    image_path = "temp_image.jpg"
    with open(image_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    face_emotion, text_emotion, final_emotion, songs = predict_and_recommend(text_input, image_path)
    col1, col2, col3 = st.columns([1,1,1])

    # Column 1: Face image
    with col1:
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        st.image(img_rgb, caption=f"Face Emotion: {face_emotion}", use_container_width=True)

    # Column 2: Emotions
    with col2:
        st.markdown(f"**Text Emotion:** {text_emotion}")
        st.markdown(f"**Final Emotion:** {final_emotion}")

    # Column 3: Top 3 Songs
    with col3:
        st.markdown("**Top 3 Recommended Songs:**")
        for i, row in songs.iterrows():
            st.markdown(f"{i+1}. [{row['song_name']}]({row['song_url']})")
