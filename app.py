import streamlit as st
import pandas as pd
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import time

# ===== PAGE CONFIG =====
st.set_page_config(page_title="Lead Qualifier Bot", page_icon="🎯", layout="wide")

# ===== LOAD MODELS (cached so it only loads once) =====
@st.cache_resource
def load_models():
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return classifier, embedder

classifier, embedder = load_models()

INTENT_LABELS = ["ready to purchase soon", "actively interested", "just exploring options", "not interested"]
IDEAL_PROFILE = "small to medium business actively looking to grow, budget available, urgent need"

# ===== USAGE TRACKING (session-based) =====
if "usage_log" not in st.session_state:
    st.session_state.usage_log = {"total_leads_scored": 0, "total_inference_calls": 0}


def score_lead(name, business_type, notes):
    # ---- ROBUST INPUT HANDLING: never crash ----
    if not name or not str(name).strip():
        name = "Unknown"
    if not business_type or not str(business_type).strip():
        business_type = "Unspecified"
    if not notes or not str(notes).strip():
        return 0.0, "insufficient data", "Notes field khali tha — score nahi diya ja saka."

    try:
        result = classifier(str(notes), INTENT_LABELS)
        top_label = result['labels'][0]
        intent_score = result['scores'][0]

        emb1 = embedder.encode(str(business_type), convert_to_tensor=True)
        emb2 = embedder.encode(IDEAL_PROFILE, convert_to_tensor=True)
        biz_similarity = util.cos_sim(emb1, emb2).item()

        final_score = round((intent_score * 0.7 + biz_similarity * 0.3) * 100, 2)

        st.session_state.usage_log["total_leads_scored"] += 1
        st.session_state.usage_log["total_inference_calls"] += 2

        reasoning = (f"Notes ka predicted intent: '{top_label}' ({intent_score*100:.1f}% confidence). "
                     f"Business type '{business_type}' ideal profile se {biz_similarity*100:.1f}% match karta hai.")

        return final_score, top_label, reasoning

    except Exception as e:
        return 0.0, "error", f"Processing me error aaya: {str(e)}"


# ===== UI =====
st.title("🎯 Lead Qualifier Bot")
st.caption("NLP-powered lead scoring — zero-shot classification + semantic similarity")

tab1, tab2, tab3 = st.tabs(["Single Lead", "Bulk CSV", "Usage Stats"])

# ---- TAB 1: SINGLE LEAD ----
with tab1:
    st.subheader("Score a single lead")
    name_in = st.text_input("Name")
    biz_in = st.text_input("Business Type")
    notes_in = st.text_area("Notes", height=100)

    if st.button("Score Lead", type="primary"):
        with st.spinner("Analyzing..."):
            try:
                score, intent, reasoning = score_lead(name_in, biz_in, notes_in)
                st.metric("Score", f"{score}/100")
                st.write(f"**Predicted Intent:** {intent}")
                st.write(f"**Reasoning:** {reasoning}")
            except Exception as e:
                st.error(f"⚠️ Kuch ghalat ho gaya: {str(e)}. Please dobara try karein.")

# ---- TAB 2: BULK CSV WITH PROGRESS ----
with tab2:
    st.subheader("Upload CSV (columns: name, business_type, notes)")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"CSV read nahi ho saki: {str(e)}")
            df = None

        if df is not None:
            required_cols = {"name", "business_type", "notes"}
            if not required_cols.issubset(set(df.columns)):
                st.error(f"CSV me ye columns chahiye: {required_cols}")
            elif df.empty:
                st.error("CSV khali hai")
            else:
                if st.button("Score & Rank All", type="primary"):
                    scores, intents, reasons = [], [], []
                    total = len(df)
                    progress_bar = st.progress(0, text="Starting...")

                    for idx, row in enumerate(df.itertuples()):
                        try:
                            s, i, r = score_lead(row.name, row.business_type, row.notes)
                        except Exception as e:
                            s, i, r = 0.0, "error", str(e)
                        scores.append(s)
                        intents.append(i)
                        reasons.append(r)
                        progress_bar.progress((idx + 1) / total, text=f"Processing lead {idx+1}/{total}")

                    df['score'] = scores
                    df['predicted_intent'] = intents
                    df['reasoning'] = reasons
                    df = df.sort_values(by='score', ascending=False).reset_index(drop=True)

                    progress_bar.empty()
                    st.success(f"✅ {total} leads scored and ranked!")
                    st.dataframe(df, use_container_width=True)

                    csv_out = df.to_csv(index=False).encode('utf-8')
                    st.download_button("Download Results CSV", csv_out, "scored_leads.csv", "text/csv")

# ---- TAB 3: USAGE STATS ----
with tab3:
    st.subheader("📊 Usage Stats")
    st.write(f"Total leads scored: {st.session_state.usage_log['total_leads_scored']}")
    st.write(f"Total inference calls: {st.session_state.usage_log['total_inference_calls']}")
    st.info("Ye bot local open-source models use karta hai — koi paid API call nahi, isliye per-lead cost $0 hai.")
