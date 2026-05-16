# Part 4 — AI Solution Design for a Business Problem

## Automated Sentiment-Based Ticket Routing for Customer Support Operations

---

## Overview

This part presents a complete AI solution design for a real-world business problem. Rather than training a model, Part 4 requires thinking end-to-end: defining the problem, selecting the correct AI task type, planning data collection, recommending an architecture, designing an evaluation framework, and anticipating responsible AI risks — the complete thought process a practitioner goes through before writing a single line of model code.

**Selected Domain:** Customer Support (from `ai_usecase_reference_catalog.csv`)  
**Selected Problem:** Ticket Sentiment Routing  
**Reference KPI Data:** `business_kpi_sample.csv`

---

## Business Domain and Problem Definition

### Industry Context

A growing B2C e-commerce company handles approximately **2,700–3,200 customer support tickets per month** across five channels: email, chat, social media, phone, and a mobile app. As the business has scaled, ticket volume has grown ~20% year-on-year, but support headcount has not kept pace.

The result is three compounding operational failures:

1. **Triage bottleneck:** Every incoming ticket is read by a senior agent who manually decides which team should handle it (billing, logistics, returns, or general). This process consumes ~450–500 agent-hours per month — time that could be spent resolving tickets instead.

2. **Misrouting errors:** Around 7–8% of tickets are sent to the wrong team and must be re-routed. Each re-route adds 10–15 hours to average resolution time and frustrates both the customer and the receiving agent.

3. **Urgency blindness:** Highly urgent negative tickets (payment failures, missing orders, account lockouts) sit in the same shared queue as low-urgency general enquiries. High-urgency issues are not consistently escalated faster.

The combined effect: average resolution time of ~35 hours and a Customer Satisfaction (CSAT) score of 6.5/10, below the industry benchmark of 7.5.

### The Core Problem Statement

> **The current triage process cannot distinguish ticket urgency or intent at scale, causing high-urgency customer complaints to be treated identically to routine enquiries — resulting in delayed resolutions, agent inefficiency, and poor customer experience.**

The goal is to build an AI system that reads each incoming message the moment it arrives and instantly assigns:
- A **sentiment label** (negative / neutral / positive) — to set priority
- An **intent label** (billing / logistics / returns / general) — to determine routing destination

---

## AI Task Type Identification and Justification

### Selected Task: Multi-task Text Classification

The AI system solves two simultaneous classification problems per incoming message:

**Task A — Sentiment Classification (3 classes)**

| Class | Definition |
|---|---|
| `negative` | Customer is frustrated, upset, or expressing dissatisfaction |
| `neutral` | Customer has a routine enquiry or informational request |
| `positive` | Customer is satisfied, grateful, or leaving positive feedback |

**Task B — Intent / Topic Classification (4 classes)**

| Class | Routed To |
|---|---|
| `billing` | Billing and payments team |
| `logistics` | Delivery and shipping team |
| `returns` | Returns and refunds team |
| `general` | General support pool |

Together, sentiment + intent determine routing destination and priority level. A `negative + logistics` ticket goes to the logistics team immediately. A `positive + general` ticket can be handled with a low-priority automated acknowledgement.

### Why Text Classification — Not Another AI Task Type?

| AI Task Type | Reason Not Applicable |
|---|---|
| Object detection / image classification | Requires images; our input is text |
| Regression | Predicts continuous values; routing requires discrete categories |
| Unsupervised clustering | Can discover topic groups but cannot assign priority or sentiment labels without ground truth |
| Generative AI (text generation) | Useful for drafting responses, not for routing decisions |
| **Text Classification** | ✓ Assigns discrete predefined labels to variable-length text input — exactly what routing requires |

---

## Data Requirement Plan

### Data Sources

| Source | Description | Format | Volume Needed |
|---|---|---|---|
| Historical support tickets | Past resolved tickets with agent-assigned routing outcome | CSV / DB | ≥ 10,000 labelled |
| CSAT scores | Post-resolution satisfaction score as sentiment proxy | Integer (1–10) | Same tickets |
| Channel metadata | Email, chat, social, phone, app | Categorical | Same tickets |
| Urgency flags | Whether the ticket was manually escalated | Binary | Same tickets |
| Resolution outcomes | Time to resolve, re-route count | Numeric | Historical records |
| Active annotations | New labels from ongoing human review of low-confidence predictions | CSV | ~200–300 / month |
| Customer profile (optional) | Past ticket history, loyalty tier | Structured (CRM) | Optional enhancement |

### Data Collection Strategy

**Historical data (for initial training):**
Export all resolved tickets from the past 18 months from the ticketing platform (Zendesk, Freshdesk, ServiceNow). Each ticket already has a routing outcome (the team it was sent to) and a post-resolution CSAT score. These form the ground truth labels for both intent and sentiment.

**Active labelling (for continuous improvement):**
A small labelling team (2–3 agents, 2 hours/week) annotates tickets where the deployed model's confidence score falls below 0.70. This active learning pipeline keeps training data current as language patterns evolve with new products and promotions.

**Minimum viable training size:**
- LSTM trained from scratch: ~8,000–10,000 labelled messages
- DistilBERT fine-tuning (transfer learning): ~2,000–3,000 messages sufficient for competitive performance

### Data Quality Considerations

- **Label noise:** Agent-assigned routing labels may contain ~5–8% errors (consistent with the error rate seen in the KPI data). Majority-vote labelling or label smoothing should be applied.
- **Class imbalance:** Billing and logistics tickets are likely more frequent than returns and general. Stratified sampling or class-weighted cross-entropy loss must be used.
- **Privacy (PII):** Messages may contain names, order numbers, addresses, partial payment information. A PII masking step (using tools like Microsoft Presidio or custom regex) must run before any ticket text enters the NLP pipeline — required for GDPR, DPDPA (India), and CCPA compliance.
- **Language variation:** Social media messages contain abbreviations, emojis, and informal syntax that differ substantially from formal email language. Channel should be included as a feature or used to segment training data. If significant non-English traffic exists, a multilingual model (XLM-RoBERTa) is required.

---

## Model / Architecture Recommendation

### Recommended: Fine-tuned DistilBERT (Multi-task)

After evaluating candidate architectures against the constraints of this deployment — real-time processing, ~3,000 tickets/month, limited labelled data — **fine-tuned DistilBERT** is the recommended production model.

| Architecture | Pros | Cons | Verdict |
|---|---|---|---|
| TF-IDF + Logistic Regression | Fast, interpretable, low compute | Cannot handle negation or context well | Good baseline only |
| Bidirectional LSTM | Captures word order and context | Needs large dataset from scratch; sequential computation | Viable interim model |
| Full BERT | State-of-the-art accuracy | 110M parameters; ~100ms inference latency; high memory | Too slow for real-time |
| **DistilBERT** | **97% of BERT accuracy, 60% fewer parameters, 40% faster inference** | Slightly lower accuracy on complex text | **Best production fit** |
| GPT-4 via API | Very strong zero-shot | Expensive per call; latency unpredictable; no offline option | Viable for low volume; costly at scale |

### Architecture Diagram

```
Input: customer_message (max 128 tokens) + channel prefix
│
DistilBERT Encoder (6 transformer layers, 768-dim hidden states)
│
[CLS] token representation
│
├── Task A Head: Dense(256, relu) → Dropout(0.2) → Dense(3, softmax)   → SENTIMENT
└── Task B Head: Dense(256, relu) → Dropout(0.2) → Dense(4, softmax)   → INTENT
```

Both heads share the same DistilBERT encoder (multi-task learning). The shared encoder is forced to learn representations useful for both sentiment and intent simultaneously — this typically improves both tasks compared to training separate models.

### Training Configuration

| Parameter | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Learning rate | 2e-5 |
| Epochs | 4–6 with early stopping (patience=2) |
| Batch size | 16 or 32 |
| Optimiser | AdamW with linear warmup schedule |
| Loss | Weighted cross-entropy (handles class imbalance) |
| Max sequence length | 128 tokens |

### Development Phases

| Phase | Duration | Model | Purpose |
|---|---|---|---|
| Phase 1 | Week 1–2 | TF-IDF + Logistic Regression | Establish baseline; validate label pipeline |
| Phase 2 | Week 3–5 | Bidirectional LSTM | Improve baseline; validate data pipeline |
| Phase 3 | Week 6–10 | Fine-tuned DistilBERT | Production candidate |
| Phase 4 | Ongoing | Active learning + retraining | Maintain performance as language drifts |

---

## Evaluation Plan

### Technical Metrics

**Sentiment Classification (Task A):**

| Metric | Target | Rationale |
|---|---|---|
| Macro F1-score | ≥ 0.88 | Balances precision and recall across all 3 sentiment classes equally |
| Recall — Negative class | ≥ 0.90 | Missing a frustrated customer is more costly than a false alarm |
| Inference latency | < 50 ms/ticket | Real-time requirement; must not slow ticket intake |

**Intent Classification (Task B):**

| Metric | Target | Rationale |
|---|---|---|
| Macro F1-score | ≥ 0.85 | All four routing categories are operationally critical |
| Routing Precision | ≥ 0.90 | A misrouted ticket wastes agent time on the wrong team |
| Per-class F1 | ≥ 0.80 for all classes | No single class should be consistently poorly served |

**Evaluation Protocol:**
- Hold-out test set: 20% of all labelled data, never seen during training
- 5-fold stratified cross-validation to detect overfitting before final test evaluation
- Monthly evaluation on new production tickets to detect model drift
- Automatic retraining trigger: if Macro F1 drops > 5 percentage points from deployment baseline

### Business (Operational) KPIs

| KPI | Baseline | Target (12 months) | Measurement |
|---|---|---|---|
| Average ticket resolution time | ~35 hours | ≤ 24 hours (−30%) | Ticketing platform timestamps |
| Manual triage hours per month | ~475 hours | ≤ 100 hours (−79%) | Agent time-tracking |
| Misrouting rate | ~7–8% | ≤ 2% | Re-route events in ticketing system |
| Customer CSAT score | 6.5 / 10 | ≥ 7.5 / 10 | Post-resolution survey |
| Agent time spent on triage | ~40% | < 10% | Time-tracking reports |

KPI data from `business_kpi_sample.csv` shows that the post-deployment period already demonstrates meaningful improvements across all four metrics — manual hours down ~20%, resolution time down ~30%, error rate down ~29%, and CSAT trending toward 7.5. This supports the feasibility of the targets.

---

## Responsible AI Considerations

The AI use case catalog identifies two primary risks: **misrouting of urgent tickets** and **language bias**. A full responsible AI review covers five dimensions:

### 1. Fairness

**Risk:** Customers who write in informal English, dialects, or non-standard register (common on social media) may have their tickets classified with lower accuracy than customers using formal email language. This creates a systematic service quality gap along lines that may correlate with demographics.

**Mitigation:**
- Disaggregate model evaluation by channel (social vs email) and by detected text formality level
- Actively collect and label training data from underrepresented communication styles
- Use XLM-RoBERTa if significant non-English traffic is identified
- Monitor per-segment accuracy monthly in the production dashboard

### 2. Transparency and Explainability

**Risk:** Agents and managers cannot explain to a customer or auditor why a ticket was routed a specific way. Black-box decisions erode trust and create accountability gaps.

**Mitigation:**
- Display the AI's routing reasoning to each receiving agent: *"Routed to Billing (91% confidence) — key signals: 'payment', 'not processed', 'three days'"*
- Use LIME or attention weights to highlight the three most influential words in each classification decision
- Maintain a complete decision log: ticket ID, model version, predicted labels, confidence scores, top-3 influential tokens, agent override (if any)

### 3. Privacy and Data Protection

**Risk:** Customer messages contain PII — full names, order numbers, addresses, phone numbers, partial card details. Using this data without proper controls violates GDPR (EU), DPDPA (India), and CCPA (California).

**Mitigation:**
- Apply automated PII detection and masking (Microsoft Presidio or equivalent) before any ticket text enters the NLP pipeline
- Store all training data in an access-controlled warehouse with full audit logging
- Define a data retention policy — training data is not retained longer than operationally necessary
- Rely on legitimate interest or explicit consent clauses in the platform's privacy policy

### 4. Human Oversight

**Risk:** Full automation of routing removes the human check that catches edge cases — sarcasm, sensitive complaints involving discrimination or harassment, legal threats — which a text classifier may mishandle.

**Mitigation:**
- Deploy initially in **human-in-the-loop** mode: the AI *recommends* routing; a senior agent confirms
- After 30-day agreement rate exceeds 95%, transition to **human-on-the-loop** mode: AI routes automatically, but every decision is one-click overrideable
- Hard rule: any ticket containing sensitive keywords (legal, harassment, discrimination, threat) is always routed to a senior agent, bypassing the model entirely
- Track override rate monthly; a rising override rate is an early signal of model degradation

### 5. Model Drift and Reliability

**Risk:** Language evolves with new products, promotions, and external events. A model trained in 2024 may degrade significantly by 2026 without monitoring.

**Mitigation:**
- Monthly F1-score evaluation on new production tickets with automated alerting if F1 drops >5pp
- Active learning pipeline: low-confidence tickets (confidence < 0.70) are flagged for human review and added to the next retraining batch
- Model version registry: every deployed version logged with training data snapshot, evaluation metrics, and deployment date — enabling controlled rollback if a new version underperforms

---

## One-Page Solution Summary

| Dimension | Detail |
|---|---|
| **Domain** | Customer Support |
| **Business Problem** | Manual ticket triage consumes ~475 hrs/month, has 7–8% error rate, and cannot prioritise urgent tickets, resulting in 35-hour avg resolution time and CSAT of 6.5/10 |
| **AI Task** | Multi-task text classification: Sentiment (3 classes) + Intent (4 classes) |
| **Data Required** | ≥10,000 historical resolved tickets with routing + CSAT labels; PII masked; active learning pipeline for ~200 new labels/month |
| **Recommended Model** | Fine-tuned DistilBERT with two classification heads (multi-task); <50ms inference; 97% of BERT accuracy at 60% fewer parameters |
| **Technical KPIs** | Macro F1 ≥ 0.88 (sentiment), ≥ 0.85 (intent); Negative recall ≥ 0.90; Inference < 50ms |
| **Business KPIs** | Resolution time ≤ 24 hrs (−30%); Triage hours ≤ 100/month (−79%); Misrouting ≤ 2%; CSAT ≥ 7.5 |
| **Responsible AI** | Fairness (channel/language monitoring), Transparency (reasoning shown to agents, decision log), Privacy (PII masking, GDPR compliance), Human Oversight (human-in-the-loop → human-on-the-loop transition, sensitive keyword bypass), Reliability (drift monitoring, active learning, version registry) |

---

## How to Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd part-4-ai-solution-design

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place the two reference CSVs in the project directory
#    - ai_usecase_reference_catalog.csv
#    - business_kpi_sample.csv

# 4. Launch the notebook
jupyter notebook notebook.ipynb
```

All plots are written to `results/`. No model training is performed in Part 4 — the notebook focuses on data exploration, design documentation, and visualisation of KPI trends.

---

## Repository Structure

```
part-4-ai-solution-design/
│
├── README.md
├── notebook.ipynb                        # Full solution design with analysis
├── requirements.txt
│
└── results/
    ├── ai_pipeline_diagram.png           # AI triage pipeline flow
    ├── data_requirements.png             # Data sources bar chart
    ├── model_comparison_radar.png        # Multi-criteria model comparison
    ├── kpi_trends.png                    # Business KPI pre/post trends
    ├── responsible_ai_assessment.png     # Risk vs mitigation chart
    └── business_impact_table.png        # Expected business impact summary
```

---

## Dependencies

| Library | Purpose |
|---|---|
| Pandas | Load and analyse reference CSV files |
| NumPy | Numerical computations for charts |
| Matplotlib | All visualisations |
| Seaborn | Heatmap for channel × sentiment analysis |
