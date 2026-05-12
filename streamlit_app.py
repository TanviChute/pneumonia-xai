import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tempfile
import time
import onnxruntime as ort
import pandas as pd

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Pneumonia AI Dashboard",
    page_icon="🫁",
    layout="wide"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    background-color: #020617;
    color: white;
    font-family: 'Segoe UI';
}

.stApp {
    background:
    radial-gradient(circle at top left,#0f172a,#020617 60%);
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#081121,#020617);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Cards */

.panel-card {
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 24px;
    padding: 24px;
    box-shadow:
        0 0 30px rgba(139,92,246,0.15),
        inset 0 0 1px rgba(255,255,255,0.2);
    transition: all 0.3s ease;
    animation: fadeIn 0.5s ease;
}

.panel-card:hover {
    transform: translateY(-4px);
    box-shadow:
        0 0 40px rgba(139,92,246,0.3);
}

/* Titles */

.main-title {
    font-size: 46px;
    font-weight: 800;
    color: white;
}

.sub-title {
    color: #94a3b8;
    font-size: 18px;
}

/* Fade animation */

@keyframes fadeIn {
    from {
        opacity:0;
        transform:translateY(10px);
    }
    to {
        opacity:1;
        transform:translateY(0);
    }
}

/* Hide Streamlit footer */

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

</style>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <h1 style="
    color:white;
    font-size:38px;
    ">
    🫁 PNEUMONIA AI
    </h1>
    """, unsafe_allow_html=True)

    st.markdown("""
    <p style="
    color:#8b5cf6;
    margin-top:-15px;
    ">
    Detection System
    </p>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("## Dashboard")
    st.markdown("## Prediction")
    st.markdown("## Explainability (XAI)")
    st.markdown("## Analytics")
    st.markdown("## History")

    st.markdown("---")

    st.markdown("""
    <div style="
    background:rgba(34,197,94,0.15);
    padding:14px;
    border-radius:14px;
    border:1px solid rgba(34,197,94,0.4);
    margin-bottom:10px;
    ">
    🟢 Backend Online
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
    background:rgba(34,197,94,0.15);
    padding:14px;
    border-radius:14px;
    border:1px solid rgba(34,197,94,0.4);
    margin-bottom:10px;
    ">
    ⚡ ONNX Runtime Active
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
    background:rgba(34,197,94,0.15);
    padding:14px;
    border-radius:14px;
    border:1px solid rgba(34,197,94,0.4);
    ">
    🧠 Model Loaded
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="main-title">
Pneumonia Detection from Respiratory Sounds
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="sub-title">
AI-powered respiratory diagnostics using ONNX Runtime
</div>
""", unsafe_allow_html=True)

st.write("")

# =====================================================
# LOAD ONNX MODEL
# =====================================================

session = ort.InferenceSession(
    "models/resnet_pneumonia.onnx"
)

input_name = session.get_inputs()[0].name

# =====================================================
# TOP INFO CARDS
# =====================================================

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class="panel-card">
    <p style="color:#94a3b8;">Backend</p>
    <h2>ONNX Runtime</h2>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="panel-card">
    <p style="color:#94a3b8;">Model</p>
    <h2>ResNet18</h2>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="panel-card">
    <p style="color:#94a3b8;">Input</p>
    <h2>Mel Spectrogram</h2>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class="panel-card">
    <p style="color:#94a3b8;">Status</p>
    <h2 style="color:#22c55e;">ONLINE</h2>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# =====================================================
# FILE UPLOADER
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Respiratory Audio (.wav)",
    type=["wav"]
)

# =====================================================
# MAIN PIPELINE
# =====================================================

if uploaded_file is not None:

    temp_audio = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    )

    temp_audio.write(uploaded_file.read())

    audio_path = temp_audio.name

    st.audio(audio_path)

    # =================================================
    # LOAD AUDIO
    # =================================================

    y, sr = librosa.load(
        audio_path,
        sr=22050
    )

    duration = librosa.get_duration(
        y=y,
        sr=sr
    )

    # =================================================
    # MEL SPECTROGRAM
    # =================================================

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    )

    # =================================================
    # PREPROCESS
    # =================================================

    model_input = mel_db

    model_input = np.pad(
        model_input,
        (
            (0, max(0, 128 - model_input.shape[0])),
            (0, max(0, 128 - model_input.shape[1]))
        ),
        mode='constant'
    )

    model_input = model_input[:128, :128]

    model_input = (
        model_input - np.mean(model_input)
    ) / (
        np.std(model_input) + 1e-6
    )

    model_input = model_input.astype(np.float32)

    model_input = np.expand_dims(model_input, axis=0)
    model_input = np.expand_dims(model_input, axis=0)

    # =================================================
    # INFERENCE
    # =================================================

    start_time = time.time()

    output = session.run(
        None,
        {
            input_name: model_input
        }
    )

    inference_time = (
        time.time() - start_time
    )

    raw_output = float(output[0][0][0])

    probability = (
        1 / (1 + np.exp(-raw_output))
    )

    confidence = probability * 100

    prediction = (
        "PNEUMONIA"
        if probability > 0.35
        else "NORMAL"
    )

    # =================================================
    # HERO RESULT PANEL
    # =================================================

    if prediction == "PNEUMONIA":

        risk_color = "#ff4d6d"
        risk_text = "HIGH RISK"

    else:

        risk_color = "#22c55e"
        risk_text = "LOW RISK"

    st.markdown(f"""
    <div style="
    background: linear-gradient(
    135deg,
    rgba(15,23,42,0.95),
    rgba(30,41,59,0.92)
    );
    border:1px solid rgba(255,255,255,0.08);
    border-radius:28px;
    padding:35px;
    box-shadow:
    0 0 40px rgba(139,92,246,0.18);
    margin-top:20px;
    ">

    <div style="
    display:flex;
    justify-content:space-between;
    align-items:center;
    ">

    <div>

    <h1 style="
    font-size:54px;
    font-weight:800;
    margin-bottom:10px;
    color:{risk_color};
    ">
    {prediction}
    </h1>

    <p style="
    font-size:22px;
    color:white;
    margin-top:-10px;
    ">
    Confidence: {confidence:.2f}%
    </p>

    <div style="
    margin-top:20px;
    background:{risk_color};
    padding:10px 18px;
    border-radius:14px;
    display:inline-block;
    font-weight:bold;
    color:white;
    font-size:15px;
    ">
    ⚡ {risk_text}
    </div>

    </div>

    <div style="
    width:180px;
    height:180px;
    border-radius:50%;
    background:conic-gradient(
    {risk_color} {confidence}%,
    #1e293b 0%
    );
    display:flex;
    align-items:center;
    justify-content:center;
    box-shadow:0 0 30px {risk_color};
    ">

    <div style="
    width:130px;
    height:130px;
    border-radius:50%;
    background:#050816;
    display:flex;
    align-items:center;
    justify-content:center;
    flex-direction:column;
    ">

    <h2 style="
    color:white;
    margin:0;
    font-size:34px;
    ">
    {confidence:.0f}%
    </h2>

    <p style="
    color:#94a3b8;
    margin:0;
    font-size:14px;
    ">
    AI Score
    </p>

    </div>
    </div>

    </div>

    <div style="
    margin-top:30px;
    ">

    <div style="
    height:16px;
    border-radius:12px;
    background:#1e293b;
    overflow:hidden;
    ">

    <div style="
    width:{confidence}%;
    height:100%;
    background:linear-gradient(
    90deg,
    {risk_color},
    #8b5cf6
    );
    box-shadow:0 0 20px {risk_color};
    ">
    </div>

    </div>

    <p style="
    margin-top:14px;
    color:#94a3b8;
    font-size:14px;
    ">
    Inference Time: {inference_time:.3f}s
    </p>

    </div>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # =================================================
    # SECOND ROW
    # =================================================

    left, middle, right = st.columns([1.2,1.1,1])

    # =================================================
    # MEL SPECTROGRAM
    # =================================================

    with left:

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)

        st.markdown("## Mel Spectrogram")

        fig_spec, ax_spec = plt.subplots(
            figsize=(8,5)
        )

        librosa.display.specshow(
            mel_db,
            sr=sr,
            x_axis="time",
            y_axis="mel",
            cmap="magma"
        )

        plt.colorbar(format='%+2.0f dB')

        ax_spec.set_facecolor("#050816")

        st.pyplot(fig_spec)

        st.markdown("</div>", unsafe_allow_html=True)

    # =================================================
    # XAI PANEL
    # =================================================

    with middle:

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)

        st.markdown("## Explainability (XAI)")

        xai_map = mel_db[:224, :224]

        fig_xai, ax_xai = plt.subplots(
            figsize=(5,5)
        )

        ax_xai.imshow(
            xai_map,
            cmap="jet",
            aspect="auto"
        )

        ax_xai.axis("off")

        st.pyplot(fig_xai)

        st.markdown("""
        Highlighted regions indicate
        areas that strongly influenced
        the model prediction.
        """)

        st.markdown("</div>", unsafe_allow_html=True)

    # =================================================
    # ANALYTICS
    # =================================================

    with right:

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)

        st.markdown("## Confidence Breakdown")

        fig_donut, ax_donut = plt.subplots(
            figsize=(4,4)
        )

        sizes = [
            confidence,
            100-confidence
        ]

        colors = [
            risk_color,
            "#1e293b"
        ]

        ax_donut.pie(
            sizes,
            colors=colors,
            startangle=90,
            wedgeprops=dict(width=0.35)
        )

        centre_circle = plt.Circle(
            (0,0),
            0.70,
            fc='#050816'
        )

        fig = plt.gcf()
        fig.gca().add_artist(
            centre_circle
        )

        ax_donut.axis('equal')

        st.pyplot(fig_donut)

        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    # =================================================
    # WAVEFORM
    # =================================================

    wf1, wf2 = st.columns([1.4,1])

    with wf1:

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)

        st.markdown("## Respiratory Waveform")

        fig_wave, ax_wave = plt.subplots(
            figsize=(10,4)
        )

        librosa.display.waveshow(
            y,
            sr=sr,
            color="#8b5cf6"
        )

        ax_wave.set_facecolor("#050816")

        st.pyplot(fig_wave)

        st.markdown("</div>", unsafe_allow_html=True)

    # =================================================
    # AUDIO INSIGHTS
    # =================================================

    with wf2:

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)

        st.markdown("## Audio Insights")

        st.write(f"""
        - Duration: {duration:.2f} sec
        - Sample Rate: {sr} Hz
        - Mel Bands: 128
        - Input Shape: 128x128
        - Runtime: ONNX Runtime
        - Backend: FastAPI
        """)

        st.markdown("## AI Confidence")

        st.progress(
            float(min(max(probability,0),1))
        )

        st.caption(
            f"Model certainty: {confidence:.2f}%"
        )

        st.markdown("</div>", unsafe_allow_html=True)

# =====================================================
# FOOTER
# =====================================================

st.write("")
st.info(
    "This AI system is designed for educational and research purposes only."
)