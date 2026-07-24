# 🎯 Lead Qualifier Bot

An NLP-powered web app that takes raw lead data (name, business type, notes) and scores/ranks leads by likelihood to convert — with reasoning for every score.

Built for **Qodex Software** — Task 1 (NLP scoring script) evolved into Track D: a production-style web app with robust input handling, cost logging, and batch mode, deployed live.

🔗 **Live App:** [https://leadqualifierbot-y5p4rehqq84ajjzbmwpz7p.streamlit.app/]*

---

## 🚀 What it does

Given a lead's name, business type, and free-text notes, the bot:
1. Predicts the lead's **buying intent** from their notes using zero-shot NLP classification (no keyword rules, no training data required).
2. Measures how closely the lead's **business type** matches an ideal customer profile using semantic sentence embeddings.
3. Combines both signals into a single **score (0–100)**, with **human-readable reasoning** explaining why.
4. Ranks leads from most to least likely to convert.
5. Handles bad/missing input gracefully — the app never crashes, regardless of what's typed or uploaded.

Supports both **single-lead scoring** and **bulk CSV upload with a live progress bar**, all through a Streamlit web UI usable by non-technical users.

---

## 🧠 Approach

This project deliberately avoids hardcoded if-else rules and instead uses two pretrained NLP models:

### 1. Zero-Shot Classification — `facebook/bart-large-mnli`
The lead's notes are classified against intent labels:
- `ready to purchase soon`
- `actively interested`
- `just exploring options`
- `not interested`

Zero-shot classification lets the model understand intent from natural language **without any labeled training data** — which matters here since no historical "converted vs. not converted" dataset was available.

### 2. Semantic Similarity — `all-MiniLM-L6-v2` (Sentence Transformers)
The lead's business type is embedded and compared (cosine similarity) against a description of an ideal customer profile. This captures **meaning**, not just keyword overlap — so "software agency" and "tech consultancy" are correctly recognized as similar, unlike keyword matching.

### 3. Weighted Scoring
```
final_score = (intent_confidence * 0.7 + business_similarity * 0.3) * 100
```
Intent is weighted higher since it's a more direct buying signal than business type alone.

---

## 🤔 Why this approach (and not something else)

| Alternative | Why not used |
|---|---|
| Fine-tuned BERT classifier | Needs a labeled dataset + training time/GPU — overkill for this scope |
| Direct GPT/Claude API calls per lead | Works well, but relies on a paid external API instead of a self-contained NLP pipeline |
| Keyword/rule-based (if-else) scoring | Explicitly excluded by the task; also brittle to new phrasing |
| TF-IDF + Logistic Regression | Also requires labeled training data we don't have |

Zero-shot + embeddings gives real semantic understanding without needing training data — the most balanced option for this scope.

---

## 🛡️ Robust Input Handling

The app never crashes, regardless of input:
- Empty/missing name or business type → defaults to `"Unknown"` / `"Unspecified"`
- Empty notes → returns a clear "insufficient data" message instead of erroring
- Malformed or missing-column CSV uploads → shows a friendly error instead of crashing
- Any unexpected model/processing error is caught and shown as a readable message, not a stack trace

---

## 💰 Token/Cost Estimate

This app runs entirely on **local open-source models** (BART-MNLI + MiniLM) — there are no paid API calls, so the per-lead cost is **$0**.

If a paid LLM API (e.g. GPT-4o-mini) were used instead for per-lead reasoning:
- Estimated tokens per lead: ~150–200 tokens (input + output combined)
- Estimated cost per lead: ~$0.0001
- **Estimated monthly cost at 5,000 leads/month: ~$0.50 – $1.00**

Current setup (local models on Streamlit Community Cloud free tier): **$0/month** — only compute/hosting within the free tier is used.

---

## 🛠️ Tech Stack
- Python
- [Streamlit](https://streamlit.io/) — web UI
- [Transformers](https://huggingface.co/docs/transformers) (`facebook/bart-large-mnli`)
- [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`)
- Pandas

---

## ▶️ How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

App opens automatically at `http://localhost:8501`.

### Single Lead
Go to the **"Single Lead"** tab, enter name, business type, and notes → click **Score Lead**.

### Bulk Leads
Go to the **"Bulk CSV"** tab and upload a CSV with these columns:

```csv
name,business_type,notes
```

A sample file, `leads.csv`, is included in this repo for testing. Progress is shown live as each lead is scored, and results can be downloaded as a CSV afterward.

---

## ☁️ Live Deployment

Deployed on **Streamlit Community Cloud** (free tier):

1. Code pushed to this public GitHub repo.
2. Deployed via [share.streamlit.io](https://share.streamlit.io) — connected directly to this repo, `main` branch, `app.py` as entry point.
3. Any push to `main` automatically redeploys the live app.

> Note: Hugging Face Spaces now requires a paid PRO plan to run Gradio/Docker/Streamlit apps that use compute (only Static Spaces remain free). Streamlit Community Cloud was used instead since it remains free and required no code changes.

---

## 🔄 Handling a Change Request (Day 4 scenario)

The scoring weights (`0.7` intent / `0.3` business match) and intent labels are defined as simple variables at the top of `app.py`, so adjusting scoring behavior — e.g. changing weight balance, adding a new intent category, or adjusting the ideal customer profile — requires editing a couple of lines, not restructuring the app.

---

## 📁 Repository Structure
```
lead-qualifier-bot/
├── app.py              # Streamlit app (UI + NLP scoring logic)
├── requirements.txt    # Dependencies
└── README.md
```

---

## 👤 Author
Muhammad Yaqoob — Computer Science Undergraduate, Sukkur IBA University
