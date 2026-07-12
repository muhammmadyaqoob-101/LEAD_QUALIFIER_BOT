#  Lead Qualifier Bot

An NLP-powered bot that takes raw lead data (name, business type, notes) and scores/ranks leads by likelihood to convert — with reasoning for every score.

Built for the Week 1–2 individual task at **Qodex Software**.

---

##  What it does

Given a lead's name, business type, and free-text notes, the bot:
1. Predicts the lead's **buying intent** from their notes using zero-shot NLP classification (no keyword rules, no training data required).
2. Measures how closely the lead's **business type** matches an ideal customer profile using semantic sentence embeddings.
3. Combines both signals into a single **score (0–100)**, with **human-readable reasoning** explaining why.
4. Ranks leads from most to least likely to convert.

Supports both **single-lead scoring** and **bulk CSV upload** via a Gradio web UI.

---

## Approach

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
final_score = (intent_confidence * 0.7) + (business_similarity * 0.3) * 100
```
Intent is weighted higher since it's a more direct buying signal than business type alone.

---

##  Why this approach (and not something else)

| Alternative | Why not used |
|---|---|
| Fine-tuned BERT classifier | Needs a labeled dataset + training time/GPU — overkill for this scope |
| Direct GPT/Claude API calls per lead | Works well, but relies on a paid external API instead of a self-contained NLP pipeline |
| Keyword/rule-based (if-else) scoring | Explicitly excluded by the task; also brittle to new phrasing |
| TF-IDF + Logistic Regression | Also requires labeled training data we don't have |

Zero-shot + embeddings gives real semantic understanding without needing training data — the most balanced option for this scope.

---

##  Tech Stack
- Python
- [Transformers](https://huggingface.co/docs/transformers) (`facebook/bart-large-mnli`)
- [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`)
- [Gradio](https://www.gradio.app/) — UI
- Pandas

---

##  How to Run

1. Open the notebook in **Google Colab**.
2. Run all cells top to bottom — this installs dependencies and launches the app.
3. A Gradio link (local + public share link) will be printed at the end.

### Single Lead
Go to the **"Single Lead"** tab, enter name, business type, and notes → click **Score Lead**.

### Bulk Leads
Go to the **"Bulk CSV"** tab and upload a CSV with these columns:

```csv
name,business_type,notes
```

A sample file, `leads.csv`, is included in this repo for testing.

---

  ## Repository Structure
```
lead-qualifier-bot/
├── lead_qualifier_bot.ipynb   # Main Colab notebook (code + Gradio UI)
└── README.md
```
 Author
Muhammad Yaqoob — Computer Science Undergraduate, Sukkur IBA University


## 👤 Author
Muhammad Yaqoob — Computer Science Undergraduate, Sukkur IBA University
