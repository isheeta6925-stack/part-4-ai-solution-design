# AI Solution Design Report
## Automated Sentiment-Based Ticket Routing for Customer Support Operations

---

## 1. Business Domain and Problem Definition

### Industry Context

A growing B2C e-commerce company processes approximately **2,700–3,200 customer support tickets per month** across five channels: email, live chat, social media, phone, and a mobile app. As the business has scaled, ticket volume has grown ~20% year-on-year, but the support headcount has not kept pace with that growth.

The result is three compounding operational failures:

**Triage bottleneck:** Every incoming ticket is manually read by a senior agent who decides which team should handle it — billing, logistics, returns, or general enquiries. This process alone consumes approximately **450–500 agent-hours per month**, time that would be better spent resolving tickets.

**Misrouting errors:** Around 7–8% of tickets are sent to the wrong team and must be re-routed, adding an average of 10–15 hours to resolution time per affected ticket and creating frustration for both the customer and the receiving agent.

**Urgency blindness:** Highly urgent negative tickets (payment failures, missing orders, account lockouts) sit in the same shared queue as routine low-priority enquiries. High-urgency issues are not consistently escalated faster than standard ones.

The combined effect is an average resolution time of ~35 hours and a Customer Satisfaction (CSAT) score of 6.5 out of 10 — below the industry benchmark of 7.5.

### Problem Statement

> **The current triage process cannot distinguish ticket urgency or routing category at scale. High-urgency complaints are treated identically to routine enquiries at intake, causing delayed resolutions, wasted agent time, and poor customer experience.**

The business objective is to **reduce average resolution time by 30% and improve CSAT to 7.5 within twelve months**, without proportionally increasing headcount.

### Reference Data Insights

From `business_kpi_sample.csv`, the pre-AI baseline shows:

| Metric | Baseline Value |
|---|---|
| Manual processing hours / month | ~475 hours |
| Average resolution time | ~35.6 hours |
| Error (misrouting) rate | ~8.1% |
| Customer satisfaction score | 6.7 / 10 |

Post-deployment trends show meaningful improvements across all four KPIs, validating the business case for the AI system.

---

## 2. AI Task Type Identification and Justification

### Selected Task: Multi-task Text Classification

The system must solve two simultaneous classification problems for every incoming message:

**Task A — Sentiment Classification (3 classes)**

| Class | Definition |
|---|---|
| `negative` | Customer is frustrated, upset, or expressing dissatisfaction |
| `neutral` | Customer has a routine enquiry or informational request |
| `positive` | Customer is satisfied, grateful, or providing positive feedback |

**Task B — Intent / Topic Classification (4 classes)**

| Class | Routed To |
|---|---|
| `billing` | Billing and payments team |
| `logistics` | Delivery and shipping team |
| `returns` | Returns and refunds team |
| `general` | General support pool |

Together, sentiment and intent determine the **routing destination** and **priority level**. A `negative + logistics` ticket goes to the logistics team immediately. A `positive + general` ticket receives a low-priority automated acknowledgement.

### Why Text Classification?

| AI Task | Reason Not Applicable |
|---|---|
| Object detection | Requires images with bounding boxes; our input is text |
| Regression | Predicts continuous values; routing requires discrete categories |
| Unsupervised clustering | Can discover groups but cannot assign actionable priority labels without ground truth |
| Text generation | Useful for drafting responses, not for routing decisions |
| **Text Classification** | ✓ Assigns discrete, predefined labels to variable-length text — exactly what routing requires |

---

## 3. Data Requirement Plan

### Required Data Sources

| Source | Description | Format | Volume |
|---|---|---|---|
| Historical support tickets | Past resolved tickets with routing outcomes | CSV / Database | ≥ 10,000 labelled |
| CSAT scores | Post-resolution satisfaction as sentiment proxy | Integer (1–10) | Same tickets |
| Channel metadata | Email, chat, social, phone, app | Categorical | Same tickets |
| Urgency flags | Whether the ticket was manually escalated | Binary | Same tickets |
| Active annotations | Human labels for low-confidence predictions | CSV | ~200–300 / month |
| Customer profile (optional) | Past ticket history, loyalty tier | Structured (CRM) | Optional |

### Collection Strategy

**Historical data:** Export all resolved tickets from the past 18 months from the ticketing platform (Zendesk, Freshdesk). Each ticket already carries a routing outcome and a CSAT score — these become the ground truth labels for intent and sentiment respectively.

**Active learning:** A small annotation team (2–3 agents, 2 hours/week) labels tickets where the deployed model's confidence score falls below 0.70. This pipeline keeps training data current as language evolves.

**Minimum viable training size:**
- Bidirectional LSTM: ~8,000–10,000 labelled messages
- DistilBERT fine-tuning: ~2,000–3,000 messages (transfer learning reduces data hunger)

### Data Quality Considerations

- **Label noise:** Agent-assigned routing labels contain ~5–8% errors. Majority-vote labelling or label smoothing is applied during training.
- **Class imbalance:** Billing and logistics tickets are more frequent than returns and general. Stratified sampling and class-weighted cross-entropy loss are used.
- **Privacy (PII):** Messages may contain names, order numbers, addresses, partial payment information. Automated PII masking (Microsoft Presidio) runs before any text enters the NLP pipeline — mandatory for GDPR, DPDPA (India), and CCPA compliance.
- **Language variation:** Social media messages contain abbreviations and informal syntax. Channel is included as a feature. XLM-RoBERTa is used if significant non-English traffic is identified.

---

## 4. Model / Architecture Recommendation

### Recommended: Fine-tuned DistilBERT (Multi-task)

| Architecture | Accuracy | Inference Speed | Data Efficiency | Decision |
|---|---|---|---|---|
| TF-IDF + Logistic Regression | Moderate | Very fast | High | Baseline only |
| Bidirectional LSTM | Good | Moderate | Moderate | Viable interim |
| Full BERT | Excellent | Slow (~100ms) | High | Too slow for real-time |
| **DistilBERT** | **Excellent** | **Fast (<50ms)** | **High** | **✓ Recommended** |
| GPT-4 via API | Excellent | Variable | Very high | Too costly at scale |

DistilBERT retains 97% of BERT's accuracy with 60% fewer parameters and 40% lower inference latency. With ~33,000 tickets per year and a real-time processing requirement, inference speed is as critical as accuracy.

### Architecture

```
Input: customer_message (max 128 tokens)
│
DistilBERT Encoder
(6 transformer layers, 768-dim hidden states)
│
[CLS] token representation
│
├── Sentiment Head
│   Dense(256, relu) → Dropout(0.2) → Dense(3, softmax)
│   → negative / neutral / positive
│
└── Intent Head
    Dense(256, relu) → Dropout(0.2) → Dense(4, softmax)
    → billing / logistics / returns / general
```

Both heads share the DistilBERT encoder (multi-task learning). This forces the encoder to learn representations useful for both tasks simultaneously, improving generalisation compared to training two separate models.

### Training Configuration

| Parameter | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Learning rate | 2e-5 |
| Epochs | 4–6 with early stopping (patience=2) |
| Batch size | 32 |
| Optimiser | AdamW with linear warmup |
| Loss | Class-weighted cross-entropy |
| Max sequence length | 128 tokens |

### Development Phases

| Phase | Duration | Model | Purpose |
|---|---|---|---|
| Phase 1 | Week 1–2 | TF-IDF + Logistic Regression | Baseline; validate labelling pipeline |
| Phase 2 | Week 3–5 | Bidirectional LSTM | Improve baseline; validate data pipeline |
| Phase 3 | Week 6–10 | Fine-tuned DistilBERT | Production candidate |
| Phase 4 | Ongoing | Active learning + retraining | Maintain performance as language drifts |

See `diagrams/solution_architecture.png` for the full system architecture.

---

## 5. Evaluation Plan

### Technical Metrics

**Sentiment Classification (Task A):**

| Metric | Target | Rationale |
|---|---|---|
| Macro F1-score | ≥ 0.88 | Balances precision and recall equally across all three classes |
| Recall — Negative class | ≥ 0.90 | Missing a frustrated customer is more costly than a false positive |
| Inference latency | < 50 ms / ticket | Real-time processing requirement |

**Intent Classification (Task B):**

| Metric | Target | Rationale |
|---|---|---|
| Macro F1-score | ≥ 0.85 | All four routing categories are operationally critical |
| Routing Precision | ≥ 0.90 | Misrouting wastes agent time on the wrong team |
| Per-class F1 | ≥ 0.80 for all classes | No class should be consistently under-served |

**Evaluation Protocol:**
- Hold-out test set: 20% of all labelled data, never seen during training
- 5-fold stratified cross-validation to detect overfitting
- Monthly evaluation on new production tickets to detect model drift
- Automatic retraining trigger if Macro F1 drops more than 5 percentage points from baseline

### Business (Operational) KPIs

| KPI | Baseline | Target (12 months) | Measurement |
|---|---|---|---|
| Average resolution time | ~35.6 hours | ≤ 24 hours (−30%) | Ticketing platform timestamps |
| Manual triage hours / month | ~475 hours | ≤ 100 hours (−79%) | Agent time-tracking |
| Misrouting rate | ~8.1% | ≤ 2% (−75%) | Re-route events in ticketing system |
| Customer CSAT score | 6.7 / 10 | ≥ 7.5 / 10 | Post-resolution survey |
| Agent time on triage | ~40% | < 10% | Time-tracking reports |

---

## 6. Responsible AI Considerations

### Risk 1: Fairness

**Risk:** Customers writing in informal English, dialects, or non-standard register (common on social media) may receive lower-accuracy classification than those using formal email language, creating a systematic service quality gap.

**Mitigation:**
- Evaluate model performance disaggregated by channel (social vs email) and detected text formality
- Actively collect training data from underrepresented communication styles
- Use XLM-RoBERTa if significant non-English traffic is identified
- Monitor per-segment accuracy monthly in production dashboards

### Risk 2: Transparency and Explainability

**Risk:** Agents and managers cannot explain to a customer or auditor why a ticket was routed a specific way.

**Mitigation:**
- Display routing reasoning to the receiving agent: *"Routed to Billing (91% confidence) — key signals: 'payment', 'not processed', 'three days'"*
- Use LIME or attention weights to highlight the three most influential tokens per prediction
- Maintain a complete decision log: ticket ID, model version, predicted labels, confidence scores, top-3 influential tokens, agent override flag

### Risk 3: Privacy and Data Protection

**Risk:** Messages contain PII — names, order numbers, addresses, partial payment details. Processing without controls violates GDPR, DPDPA (India), and CCPA.

**Mitigation:**
- Automated PII masking (Microsoft Presidio) before any text enters the NLP pipeline
- All training data stored in access-controlled warehouse with full audit logging
- Clear data retention policy — training data not held longer than operationally necessary
- Privacy policy references legitimate interest or explicit consent clauses

### Risk 4: Human Oversight

**Risk:** Full automation removes the human check that catches edge cases — sarcasm, complaints involving discrimination or harassment, legal threats.

**Mitigation:**
- Deploy initially in **human-in-the-loop** mode: AI recommends routing, senior agent confirms
- After 30-day agreement rate exceeds 95%, transition to **human-on-the-loop** mode: AI routes automatically, one-click override available
- Hard rule: tickets containing sensitive keywords (legal, harassment, discrimination, threat) always route to a senior agent, bypassing the model entirely
- Rising override rate monitored monthly as an early model degradation signal

### Risk 5: Model Drift and Reliability

**Risk:** Language evolves with new products and events. A model trained today may degrade significantly in 18 months without monitoring.

**Mitigation:**
- Monthly F1-score evaluation on new production tickets with automated alerting if F1 drops >5pp
- Active learning pipeline: low-confidence predictions flagged for human review and added to next training batch
- Model version registry: every deployed version logged with training data snapshot, metrics, and deployment date — enabling controlled rollback

---

## 7. One-Page Solution Summary

| Dimension | Detail |
|---|---|
| **Domain** | Customer Support — E-commerce |
| **Business Problem** | Manual triage consumes ~475 hrs/month, 8% misrouting rate, 35-hour avg resolution, CSAT 6.7/10 |
| **AI Task** | Multi-task text classification: Sentiment (3 classes) + Intent (4 classes) |
| **Data Required** | ≥10,000 historical tickets with routing + CSAT labels; PII masked; ~200 active annotations/month |
| **Recommended Model** | Fine-tuned DistilBERT, dual classification heads, <50ms inference, 97% of BERT accuracy |
| **Technical KPIs** | Macro F1 ≥ 0.88 (sentiment), ≥ 0.85 (intent); Negative recall ≥ 0.90; Latency < 50ms |
| **Business KPIs** | Resolution time ≤ 24 hrs; Triage hours ≤ 100/month; Misrouting ≤ 2%; CSAT ≥ 7.5 |
| **Responsible AI** | Fairness (channel monitoring), Transparency (agent-facing explanations + decision log), Privacy (PII masking, GDPR), Human oversight (HITL → HOTL + keyword bypass), Reliability (drift monitoring + version registry) |
| **Expected Impact** | ~350 agent-hours/month freed from triage; faster escalation of urgent tickets; improved CSAT |

---

*Dataset source: [Google Drive — Module 5 Project Files](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)*
