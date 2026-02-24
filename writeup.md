# Sentinel: MedGemma-Powered Emergency Clinical Decision Support

### Project name
**Sentinel** — MedGemma as an Interactive Clinical Reasoning Engine for Emergency Triage

### Links
- 🎥 **Video demo**: https://youtu.be/2PrztRWlChQ
- 🌐 **Live app**: https://karpeles.shinyapps.io/sentinel/
- 💻 **Source code**: https://github.com/iamkarp/MedGemma

---

### Your team
**Jason Karpeles** — Machine learning engineer and data scientist. Sole contributor responsible for clinical ML modeling, MedGemma integration, prompt engineering, agentic conversation design, and full-stack application deployment.

---

### Problem statement

Emergency departments in the United States conduct over **130 million visits per year**. Undertriage — assigning a lower acuity score than clinically warranted — is a documented cause of preventable patient harm. The Emergency Severity Index (ESI) is the standard 5-level triage protocol (ESI-1 = immediate resuscitation, ESI-5 = non-urgent), but published inter-rater variability studies show 20–30% inconsistency in ESI scoring across nurses and institutions. This gap is not a knowledge problem — it is a *reasoning under pressure* problem.

Triage nurses work alone, in fast-moving environments, with incomplete information. They must synthesize vital signs, chief complaints, medical history, and visual assessment into a single acuity decision in under 3 minutes per patient. Existing AI triage tools address this by producing a number: "ESI-2." But a number without reasoning is useless to a clinician. The nurse still has to justify the decision to a physician, decide what immediate workup to order, and determine whether the patient is safe to wait. None of that comes from a score.

**The unmet need is not prediction — it is clinical consultation at the point of triage.** Nurses need a knowledgeable colleague they can question in real time, one that speaks clinical language, understands the specific presentation in front of them, and can contextualize the quantitative signals in terms of actionable next steps.

**Why AI is the right solution**: The knowledge required — vital sign thresholds, differential diagnoses, protocol-appropriate interventions — is static, well-documented, and contained in exactly the kind of medical literature and clinical text that MedGemma was pretrained on. The challenge is not discovering new medicine; it is delivering the right slice of existing knowledge to the right nurse at the right moment, grounded in the actual patient in front of them.

**Impact potential**: A system that reduces critical undertriage (ESI-1/ESI-2 patients scored as ESI-3) by even 5% would affect roughly **6.5 million patients per year**. More importantly, it changes *who* benefits — undertriage disproportionately affects uninsured and non-English-speaking patients, because nurses must rely more heavily on subjective complaint assessment when communication is difficult. A system that anchors decisions in objective vital signs and communicates clearly reduces that disparity.

---

### Overall solution

Sentinel is built on a novel architecture we call **ML-RAG** (Machine Learning Retrieval-Augmented Generation). Traditional RAG retrieves relevant documents from a vector database to ground an LLM's response. ML-RAG instead retrieves the ML model's own learned clinical rules — the specific decision path the model followed for *this patient* — and injects them as structured context into MedGemma's prompt. The result is a system where MedGemma reasons not from general medical knowledge alone, but from the evidence the model actually used to reach its conclusion. This eliminates hallucination risk on clinical thresholds and makes the LLM's output directly traceable to quantitative evidence.

**Layer 1 — Quantitative Triage (LightGBM Ensemble)**
A 5-fold cross-validated LightGBM ensemble trained on 80,000 synthetic ED visits predicts ESI acuity. OOF Linear Weighted Kappa: **0.8969** — strong performance on a 5-class ordinal problem with severe class imbalance (ESI-3 is 9× more frequent than ESI-1). This model provides the numerical foundation: predicted ESI level and per-class probabilities (e.g., "ESI-1: 8%, ESI-2: 81%, ESI-3: 11%").

**Layer 2 — Rule Extraction (Decision Tree)**
A parallel decision tree (depth=10) extracts the *exact decision path* applicable to each patient as structured text. For example:
```
news2_score = 9.00 > 5.50 →
gcs_total = 15.00 > 8.50 →
systolic_bp = 94.00 ≤ 110.00 →
spo2 = 91.00 ≤ 93.50 →
→ PREDICT ESI-2 (confidence 81.4%)
```
This path — the precise clinical thresholds the model traversed — is injected into MedGemma's context verbatim. MedGemma receives both the patient's raw presentation and the model's quantitative reasoning chain. It is asked to interpret, not invent.

**Layer 3 — MedGemma as the Primary Reasoning Engine**
MedGemma 4B IT generates a structured **5-part clinical assessment** for every patient:

1. **Clinical Impression** — 2–3 sentence synthesis of the presentation in clinical terms
2. **Risk Level** — Critical / High / Moderate / Low with a one-sentence evidence-based justification
3. **Top Differential Diagnoses** — 3 conditions with urgency context (e.g., "STEMI — activate protocol immediately")
4. **Immediate Actions** — 3–4 specific, actionable steps for the triage nurse (e.g., "Apply supplemental O₂ targeting SpO₂ ≥94%", "Obtain 12-lead ECG within 10 minutes")
5. **Red Flags** — specific deterioration signs to escalate on (e.g., "HR increasing above 130 with continued hypotension")

**Why this output requires MedGemma, not a general-purpose LLM**: A general-purpose model asked "what should I do for a patient with SpO₂ 91% and chest pain?" produces generic advice. MedGemma, having been pretrained on clinical notes, NEJM articles, medical textbooks, and biomedical literature, produces protocol-accurate language: correct vital sign thresholds, appropriate drug names, STEMI/sepsis activation criteria, and ESI-handbook-aligned urgency language. In testing across 20+ synthetic cases, MedGemma consistently produced more clinically precise recommendations and fewer hedged non-answers than comparably sized general-purpose models.

**The Agentic Workflow — Tab 2: Clinical Conversation**

The genuinely novel feature of Sentinel is **persistent, patient-grounded conversation**. After the initial assessment, the nurse can ask MedGemma follow-up questions with full awareness of the patient context and conversation history:

- *"Is this patient safe to wait in the waiting room?"*
- *"What immediate workup should I order and in what priority?"*
- *"The patient mentions they are on warfarin — does that change anything?"*
- *"What are the contraindications I should flag before administering aspirin?"*

MedGemma maintains the conversation history, stays grounded on the current patient's specific vitals and presentation, and responds with direct, clinically actionable answers. Pre-built suggested-prompt buttons reduce cognitive load and prompt the nurse toward high-value questions they might not have thought to ask. A "New Patient" button clears the conversation and reloads the assessment for the next case.

This is what makes Sentinel an **agentic workflow**: MedGemma is not executing a single inference — it is functioning as an ongoing clinical consultant, available at every triage station, that the nurse can engage iteratively throughout the triage encounter. Each response informs the next question, mirroring how a nurse would consult a senior colleague.

---

### Technical details

**MedGemma deployment**
- Model: `google/medgemma-4b-it` served via vLLM (`--dtype bfloat16` required for Gemma3 architecture; `--max-model-len 4096`, `--max-num-seqs 4`, `--enforce-eager`)
- Serving: OpenAI-compatible REST API endpoint; the app uses the `openai` Python client pointed at the vLLM base URL
- Hardware: RTX A4000 (16GB VRAM) — model loads in ~45 seconds, inference latency ~4–8 seconds per response
- Live demo: `google/medgemma-4b-it` running on dedicated GPU instance, accessible at the deployed app
- **Clinical deployment path**: The entire stack (vLLM + Sentinel app) can be containerized with Docker and deployed on-premise in an air-gapped hospital environment. Zero PHI leaves the network. This is the single most important deployment requirement for real clinical adoption — closed models that require cloud API calls are non-starters in most health systems.

**ML pipeline**
- LightGBM: `objective=multiclass`, 5-fold stratified CV, `class_weight=balanced`, 1,000 estimators with early stopping at 50 rounds; OOF LWK = **0.8969**
- Decision Tree: `max_depth=10`, `min_samples_leaf=25`, `class_weight=balanced` — depth tuned empirically to maximize rule granularity while keeping the extracted path within MedGemma's useful context window
- Feature engineering (60+ features):
  - **NEWS2 computation**: computed from vitals (RR, SpO₂, temp, SBP, HR, GCS) — the gold-standard early warning score used in real EDs, score 0–17
  - **Clinical threshold flags**: `news2_high (≥7)`, `gcs_severe (<9)`, `spo2_critical (<90%)`, `sbp_hypotensive (<90mmHg)`, `shock_index_high (≥1.0)` — binary features that mirror actual ESI decision criteria
  - **Missingness indicators**: BP/RR/temp absent in 12% of low-acuity vs. 0% of critical patients — missingness is clinically informative, not noise
  - **Pain recoding**: `pain_score == -1` recoded as `pain_not_recorded` flag (undocumented pain correlates with lower urgency in real clinical practice)
  - **NLP keyword extraction**: chief complaint free text parsed into 5 risk-tier groups (`critical_life`: "unresponsive", "arrest"; `high_acuity`: "STEMI", "stroke"; `time_sensitive`: "appendicitis", "aortic")
  - **Mental status ordinal encoding**: unresponsive=0, drowsy=1, agitated=2, confused=3, alert=4

**Performance analysis**
- OOF Linear Weighted Kappa: **0.8969** (decision tree depth=10: 0.87; depth=3 bedside card: 0.70)
- ESI-1 recall: **0.94** — the most critical metric; missing a resuscitation-level patient is the primary harm to avoid
- ESI-2 precision: 0.81 — high enough to avoid alarm fatigue from over-escalation
- **Equity analysis**: no statistically significant undertriage disparity by sex; moderate disparity flagged for uninsured patients (p<0.05), identified as a pre-deployment monitoring requirement. The model's feature set (objective vitals + chief complaint NLP) is designed to be less susceptible to communication-based bias than purely subjective nurse assessment.

**Application stack**
- Frontend/backend: Shiny for Python with `@reactive.extended_task` for non-blocking async MedGemma inference; live model status badge (🟢 MedGemma 4B vLLM) visible in the UI confirms which model is active
- Four tabs: Clinical Assessment (ML-RAG output), Clinical Conversation (agentic Q&A), Model Insights (decision tree depth sweep, feature importance), About
- Deployed: **https://karpeles.shinyapps.io/sentinel/**
- Dataset: Triagegeist synthetic ED dataset (80,000 training / 20,000 test patients; Kaggle competition `triagegeist`)
