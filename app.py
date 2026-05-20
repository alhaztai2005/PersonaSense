import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.predict_personality import predict_personality


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="PersonaSense",
    page_icon="🧠",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS (Startup Look)
# --------------------------------------------------
st.markdown("""
<style>
body {
    background-color: #0E1117;
}

.main-title {
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    color: #A0A0A0;
    margin-bottom: 20px;
}

.card {
    background-color: #1C1F26;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 15px;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.3);
}

.trait-high {
    color: #4CAF50;
    font-weight: bold;
}

.trait-low {
    color: #FF5252;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.title("🧠 PersonaSense")
    st.markdown("### AI Personality Analyzer")

    st.markdown("---")

    st.markdown("### 📌 How to Use")
    st.write("""
    1. Enter your text  
    2. Click Analyze  
    3. View personality insights  
    """)

    st.markdown("---")
    st.markdown("### ⚙️ Model")
    st.write("TF-IDF + Stylometric + Logistic Regression")

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown('<div class="main-title">🧠 PersonaSense</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered personality insights from text</div>', unsafe_allow_html=True)

# --------------------------------------------------
# INPUT
# --------------------------------------------------
st.subheader("✍️ Enter Your Text")

user_input = st.text_area("", height=150)

# --------------------------------------------------
# BUTTON
# --------------------------------------------------
if st.button("🚀 Analyze Personality"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing personality..."):

            results = predict_personality(user_input)

        # --------------------------------------------------
        # PREP DATA
        # --------------------------------------------------
        traits = [r["trait"] for r in results]
        scores = [r["confidence"] if r["confidence"] else 0.5 for r in results]

        df = pd.DataFrame({
            "Trait": traits,
            "Score": scores
        })

        # --------------------------------------------------
        # LAYOUT
        # --------------------------------------------------
        col1, col2 = st.columns([1.2, 1])

        # ================= LEFT: RADAR =================
        with col1:
            st.markdown("### 📊 Personality Radar")

            labels = df["Trait"].values
            values = df["Score"].values

            values = np.append(values, values[0])
            angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
            angles = np.append(angles, angles[0])

            fig, ax = plt.subplots(subplot_kw=dict(polar=True))

            ax.plot(angles, values, linewidth=2)
            ax.fill(angles, values, alpha=0.3)

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(labels)

            ax.set_ylim(0, 1)
            ax.set_title("Personality Profile")

            st.pyplot(fig)

        # ================= RIGHT: REPORT =================
        with col2:
            st.markdown("### 🧠 Personality Insights")

            for r in results:

                trait_class = "trait-high" if r["label"] == "High" else "trait-low"

                st.markdown(f"""
                <div class="card">
                    <h3>{r['trait']} : <span class="{trait_class}">{r['label']}</span></h3>
                """, unsafe_allow_html=True)

                if r["confidence"] is not None:
                    st.progress(int(r["confidence"] * 100))
                    st.write(f"Confidence: {r['confidence']:.2f}")

                st.write(f"💡 {r['insight']}")

                st.markdown("</div>", unsafe_allow_html=True) 