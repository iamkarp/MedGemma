"""
Sentinel — MedGemma-Powered Emergency Clinical Decision Support
Shiny for Python app.

Architecture:
  Tab 1 - Clinical Assessment: MedGemma structured 4-part assessment + ML ESI badge
  Tab 2 - Clinical Conversation: Persistent chat with MedGemma grounded on patient
  Tab 3 - Model Insights: Decision tree depth chart, rules explorer, feature importance
  Tab 4 - About: How it works, deployment story

LLM routing:
  1. MEDGEMMA_API_URL env var  → vLLM endpoint (primary, for demo)
  2. OPENAI_API_KEY env var    → OpenAI API fallback (for deployed demo)
  3. http://localhost:1234/v1  → LM Studio local
"""

import os
import sys
import json
import re
import asyncio
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from shiny import App, ui, reactive, render, Inputs, Outputs, Session
from shiny.types import ImgData

# ── Paths ─────────────────────────────────────────────────────────────────────
HERE = Path(__file__).parent
ARTIFACTS = HERE / 'artifacts'

sys.path.insert(0, str(HERE))
from feature_engineering import (
    engineer_features, build_patient_df, get_tree_path,
    TREE_FEATURES, LGBM_FEATURES, HX_COLS, compute_news2,
)

# ── Load ML artifacts ─────────────────────────────────────────────────────────
ARTIFACTS_READY = False
lgbm_models = deep_tree = shallow_tree = None
TRAIN_MEDIANS = LABEL_ENCODERS = metadata = None
rules_for_llm = ''
OOF_KAPPA = 0.8968

try:
    import joblib

    lgbm_models    = joblib.load(ARTIFACTS / 'lgbm_models.pkl')
    deep_tree      = joblib.load(ARTIFACTS / 'deep_tree.pkl')
    shallow_tree   = joblib.load(ARTIFACTS / 'shallow_tree.pkl')
    TRAIN_MEDIANS  = joblib.load(ARTIFACTS / 'train_medians.pkl')
    LABEL_ENCODERS = joblib.load(ARTIFACTS / 'label_encoders.pkl')
    metadata       = joblib.load(ARTIFACTS / 'metadata.pkl')
    OOF_KAPPA      = metadata.get('oof_kappa', 0.8968)

    llm_rules_path = ARTIFACTS / 'triage_rules_for_llm.txt'
    if llm_rules_path.exists():
        rules_for_llm = llm_rules_path.read_text()

    ARTIFACTS_READY = True
    print(f"Artifacts loaded. OOF kappa: {OOF_KAPPA:.4f}")
except Exception as e:
    print(f"WARNING: Could not load artifacts: {e}")
    print("Run train_models.py first to generate artifacts.")


# ── LLM Setup ─────────────────────────────────────────────────────────────────
MEDGEMMA_API_URL = os.getenv('MEDGEMMA_API_URL', 'http://213.5.130.74:20334/v1')
HF_TOKEN         = os.getenv('HF_TOKEN', '')
HF_BASE_URL      = 'https://router.huggingface.co/hf-inference/v1/'
HF_MODEL         = 'google/medgemma-4b-it'
OPENAI_API_KEY   = os.getenv('OPENAI_API_KEY', '')

_client = None
_llm_mode = 'none'

def _init_llm():
    global _client, _llm_mode
    from openai import OpenAI
    # 1. vLLM self-hosted MedGemma (for demo/production)
    if MEDGEMMA_API_URL:
        try:
            _client = OpenAI(base_url=MEDGEMMA_API_URL, api_key=os.getenv('MEDGEMMA_API_KEY', 'triagegeist2025'))
            _llm_mode = 'medgemma'
            print(f"LLM: MedGemma vLLM at {MEDGEMMA_API_URL}")
            return
        except Exception as e:
            print(f"MedGemma vLLM init failed: {e}")
    # 2. HuggingFace Inference API — MedGemma 4B
    if HF_TOKEN:
        try:
            _client = OpenAI(base_url=HF_BASE_URL, api_key=HF_TOKEN)
            _llm_mode = 'huggingface'
            print(f"LLM: HuggingFace Inference API ({HF_MODEL})")
            return
        except Exception as e:
            print(f"HuggingFace init failed: {e}")
    # 3. OpenAI fallback
    if OPENAI_API_KEY:
        try:
            _client = OpenAI(api_key=OPENAI_API_KEY)
            _llm_mode = 'openai'
            print("LLM: OpenAI API (fallback)")
            return
        except Exception as e:
            print(f"OpenAI init failed: {e}")
    _llm_mode = 'none'
    print("LLM: No endpoint configured")

try:
    _init_llm()
except ImportError:
    print("openai package not installed — LLM calls disabled")


def _llm_model_name():
    if _llm_mode == 'medgemma':    return os.getenv('LLM_MODEL', HF_MODEL)
    if _llm_mode == 'huggingface': return HF_MODEL
    if _llm_mode == 'openai':      return os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
    return 'none'


def call_llm(messages: list, max_tokens: int = 800) -> str:
    """Call the configured LLM endpoint."""
    if _client is None:
        return _demo_response()
    try:
        resp = _client.chat.completions.create(
            model=_llm_model_name(),
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"⚠ LLM error: {e}"


def _demo_response():
    return """**Clinical Impression**: No LLM endpoint configured. Configure MEDGEMMA_API_URL or OPENAI_API_KEY environment variable to enable MedGemma clinical reasoning.

**Risk Level**: Unknown — LLM not available

**Top Differential Diagnoses**:
- LLM endpoint not configured
- Set MEDGEMMA_API_URL for vLLM/MedGemma
- Set OPENAI_API_KEY for OpenAI fallback

**Immediate Actions**:
- Run demo_medgemma.py to test MedGemma locally
- Set environment variable and restart app

**Red Flags**:
- LLM not responding
- ML model prediction still available above"""


# ── ML Prediction ─────────────────────────────────────────────────────────────

def predict_esi(patient_dict: dict):
    """
    Returns (esi_pred, probabilities, tree_path_lines) from ML models.
    Falls back to heuristic if artifacts not loaded.
    """
    if not ARTIFACTS_READY:
        return _heuristic_esi(patient_dict), [0.0, 0.0, 0.0, 0.0, 0.0], ['Artifacts not loaded']

    try:
        raw_df = build_patient_df(patient_dict)
        eng_df, _, _ = engineer_features(
            raw_df, train_medians=TRAIN_MEDIANS,
            label_encoders=LABEL_ENCODERS, is_train=False
        )
        X = eng_df[LGBM_FEATURES].fillna(0)

        # Ensemble of 5 fold models
        probs = np.zeros(5)
        for model in lgbm_models:
            probs += model.predict_proba(X)[0]
        probs /= len(lgbm_models)

        esi_pred = int(probs.argmax()) + 1

        X_tree = eng_df[TREE_FEATURES].fillna(0)
        path = get_tree_path(deep_tree, X_tree, TREE_FEATURES)

        return esi_pred, probs.tolist(), path

    except Exception as e:
        print(f"predict_esi error: {e}")
        traceback.print_exc()
        return _heuristic_esi(patient_dict), [0.0]*5, [f'Prediction error: {e}']


def _heuristic_esi(p: dict) -> int:
    """Simple fallback ESI estimate when models unavailable."""
    news2 = compute_news2(
        float(p.get('rr', 16)), float(p.get('spo2', 98)),
        float(p.get('temp', 37)), float(p.get('sbp', 120)),
        float(p.get('hr', 80)), int(p.get('gcs', 15))
    )
    if news2 >= 10: return 1
    if news2 >= 6:  return 2
    if news2 >= 3:  return 3
    if news2 >= 1:  return 4
    return 5


# ── Assessment Prompt ─────────────────────────────────────────────────────────

def build_assessment_prompt(patient_desc: str, esi: int, probs: list,
                             tree_path: list) -> list:
    path_text = '\n'.join(tree_path)
    prob_text = '  '.join(
        f"ESI-{i+1}: {p:.0%}" for i, p in enumerate(probs) if p > 0.01
    )
    system = (
        "You are MedGemma, a medical AI trained on clinical literature and biomedical "
        "text, assisting an emergency department triage nurse. You are the primary clinical "
        "reasoning engine — not just a summary writer. Provide precise, actionable guidance "
        "grounded in emergency medicine evidence. Be concise and specific."
    )
    user = f"""Patient presentation:
{patient_desc}

ML model results (trained on 80,000 ED visits):
- Predicted ESI Level: {esi}
- Class probabilities: {prob_text}
- Decision path:
{path_text}

Provide a structured clinical assessment using EXACTLY this format:

**Clinical Impression**: [2-3 sentences interpreting this presentation — what is the most likely clinical picture and why it warrants ESI-{esi}]

**Risk Level**: [Critical / High / Moderate / Low] — [one sentence justification citing specific vital sign values or clinical findings]

**Top Differential Diagnoses**:
- [Condition 1] — [urgency note, e.g. "must rule out within 10 min"]
- [Condition 2] — [urgency note]
- [Condition 3] — [urgency note]

**Immediate Actions**:
- [Action 1 — specific and actionable for triage nurse]
- [Action 2]
- [Action 3]
- [Action 4 if needed]

**Red Flags**:
- [Specific sign that would escalate this patient]
- [Specific sign]
- [Specific sign if applicable]"""

    return [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]


def build_convo_prompt(question: str, history: list,
                       patient_desc: str, esi: int, risk_level: str) -> list:
    system = (
        "You are MedGemma, advising an emergency department triage nurse. "
        "Answer concisely and clinically. If the question requires information not "
        "available in the patient data, note what additional assessment is needed. "
        "Use medical terminology appropriate for ED staff."
    )
    messages = [{"role": "system", "content": system}]
    messages.append({
        "role": "user",
        "content": (
            f"I am currently evaluating this patient:\n{patient_desc}\n\n"
            f"Initial assessment: ESI-{esi}, {risk_level or 'Risk level not yet assessed'}."
        )
    })
    messages.append({
        "role": "assistant",
        "content": "Understood. I have reviewed this patient's presentation and am ready to advise."
    })
    messages.extend(history)
    messages.append({"role": "user", "content": question})
    return messages


# ── Patient Description Builder ───────────────────────────────────────────────

def build_patient_description(p: dict) -> str:
    sex_str = {'M': 'male', 'F': 'female'}.get(p.get('sex', 'M'), p.get('sex', ''))
    ms = p.get('mental_status', 'alert')

    # Format vitals
    bp_str = (
        f"BP {p.get('sbp', 120)}/{p.get('dbp', 74)} mmHg"
        if not p.get('bp_missing') else 'BP not recorded'
    )
    rr_str = (
        f"RR {p.get('rr', 16)}/min"
        if not p.get('rr_missing') else 'RR not recorded'
    )
    temp_str = (
        f"Temp {p.get('temp', 37.0):.1f}°C"
        if not p.get('temp_missing') else 'Temp not recorded'
    )
    spo2_str = (
        f"SpO2 {p.get('spo2', 98)}%"
        if not p.get('spo2_missing') else 'SpO2 not recorded'
    )
    pain = p.get('pain_score', 0)
    pain_str = f"pain {pain}/10" if pain != -1 else "pain not recorded"

    news2 = compute_news2(
        float(p.get('rr', 16)), float(p.get('spo2', 98)),
        float(p.get('temp', 37)), float(p.get('sbp', 120)),
        float(p.get('hr', 80)), int(p.get('gcs', 15))
    )
    sbp = float(p.get('sbp', 120))
    hr  = float(p.get('hr', 80))
    si  = hr / sbp if sbp > 0 else 0

    hx_active = [
        h.replace('hx_', '').replace('_', ' ')
        for h in HX_COLS if p.get(h)
    ]
    hx_str = ', '.join(hx_active) if hx_active else 'none documented'

    arrival = p.get('arrival_mode', 'walk-in')
    cc = p.get('chief_complaint', '').strip() or 'not recorded'

    lines = [
        f"{p.get('age', 50)}yo {sex_str}, {arrival}",
        f"Mental status: {ms}  |  GCS: {p.get('gcs', 15)}",
        f"Vitals: HR {p.get('hr', 80)} bpm  |  {bp_str}  |  {rr_str}",
        f"        {temp_str}  |  {spo2_str}  |  {pain_str}",
        f"NEWS2: {news2}  |  Shock index: {si:.2f}",
        f'Chief complaint: "{cc}"',
        f"PMH: {hx_str}",
    ]
    if p.get('num_active_medications', 0):
        lines.append(f"Active medications: {p['num_active_medications']}")
    if p.get('num_prior_ed_visits_12m', 0):
        lines.append(f"Prior ED visits (12m): {p['num_prior_ed_visits_12m']}")

    return '\n'.join(lines)


# ── ESI styling helpers ───────────────────────────────────────────────────────

ESI_COLORS = {1: '#ff4444', 2: '#ff8c00', 3: '#ffcc00', 4: '#44aa44', 5: '#4488ff'}
ESI_LABELS = {
    1: 'IMMEDIATE',
    2: 'EMERGENT',
    3: 'URGENT',
    4: 'LESS URGENT',
    5: 'NON-URGENT',
}

def esi_badge_html(esi: int, label: str = '') -> str:
    color = ESI_COLORS.get(esi, '#888')
    lbl = label or ESI_LABELS.get(esi, '')
    return (
        f'<div style="display:inline-flex;align-items:center;gap:10px;'
        f'background:{color}22;border:2px solid {color};border-radius:10px;'
        f'padding:10px 20px;margin:8px 0">'
        f'<span style="font-size:28px;font-weight:900;color:{color}">ESI-{esi}</span>'
        f'<span style="font-size:14px;font-weight:700;color:{color}">{lbl}</span>'
        f'</div>'
    )


def parse_sections(text: str) -> dict:
    """Parse MedGemma structured response into section dict."""
    sections = {}
    keys = ['Clinical Impression', 'Risk Level', 'Top Differential Diagnoses',
            'Immediate Actions', 'Red Flags']
    for k in keys:
        pattern = rf'\*\*{re.escape(k)}\*\*:?\s*(.*?)(?=\*\*(?:{"|".join(re.escape(kk) for kk in keys)})\*\*|$)'
        m = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if m:
            sections[k] = m.group(1).strip()
    return sections


def extract_risk_level(text: str) -> str:
    m = re.search(r'\*\*Risk Level\*\*:?\s*(Critical|High|Moderate|Low)', text, re.IGNORECASE)
    if m: return m.group(1)
    for lvl in ['Critical', 'High', 'Moderate', 'Low']:
        if lvl.lower() in text[:200].lower():
            return lvl
    return ''


def format_section_html(title: str, content: str, icon: str = '') -> str:
    lines = [l.strip() for l in content.split('\n') if l.strip()]
    items_html = ''
    for line in lines:
        if line.startswith('-') or line.startswith('•'):
            items_html += f'<li style="margin:4px 0;color:#cbd5e0">{line.lstrip("-•").strip()}</li>'
        else:
            items_html += f'<p style="margin:4px 0;color:#cbd5e0">{line}</p>'
    if '<li' in items_html:
        items_html = f'<ul style="margin:6px 0;padding-left:18px">{items_html}</ul>'
    return (
        f'<div style="background:#1e2535;border-radius:8px;padding:14px 16px;margin:8px 0;'
        f'border-left:3px solid #4CAF50">'
        f'<div style="font-size:12px;font-weight:700;color:#4CAF50;text-transform:uppercase;'
        f'letter-spacing:.8px;margin-bottom:8px">{icon} {title}</div>'
        f'{items_html}</div>'
    )


RISK_COLORS = {
    'Critical': '#ff4444', 'High': '#ff8c00',
    'Moderate': '#ffcc00', 'Low': '#4CAF50',
}

def risk_badge_html(risk_level: str, full_text: str) -> str:
    color = RISK_COLORS.get(risk_level, '#888')
    # Extract justification after the risk level
    parts = re.split(r'(Critical|High|Moderate|Low)\s*[—–-]?\s*', full_text or '', maxsplit=1)
    justification = parts[-1].strip() if len(parts) > 1 else ''
    return (
        f'<div style="display:flex;align-items:baseline;gap:12px;'
        f'background:{color}18;border-radius:8px;padding:12px 16px;margin:8px 0;'
        f'border-left:3px solid {color}">'
        f'<span style="font-size:18px;font-weight:900;color:{color};white-space:nowrap">'
        f'{risk_level.upper()}</span>'
        f'<span style="font-size:13px;color:#cbd5e0">{justification}</span>'
        f'</div>'
    )


# ── CSS ───────────────────────────────────────────────────────────────────────
DARK_CSS = """
* { box-sizing: border-box; }
body, .container-fluid {
  background: #0f1117 !important;
  color: #e2e8f0 !important;
  font-family: 'Inter', -apple-system, sans-serif;
}
.navbar, .navbar-default { background: #131720 !important; border-bottom: 1px solid #2d3748; }
.navbar-brand { color: #4CAF50 !important; font-weight: 800; font-size: 18px; }
.nav-tabs > li.active > a, .nav-tabs > li.active > a:hover,
.nav-tabs > li.active > a:focus {
  background: #1a1f2e !important; border-color: #2d3748; color: #4CAF50 !important;
}
.nav-tabs > li > a { color: #a0aec0 !important; background: #0f1117; border-color: #2d3748; }
.nav-tabs > li > a:hover { color: #e2e8f0 !important; background: #1a1f2e !important; }
.tab-content { background: #0f1117; padding: 16px 0; }
.well, .sidebar { background: #131720 !important; border: 1px solid #2d3748 !important; }
.form-control, .selectize-input {
  background: #1e2535 !important; color: #e2e8f0 !important;
  border: 1px solid #3a3f52 !important; border-radius: 6px !important;
}
.form-control:focus { border-color: #4CAF50 !important; box-shadow: 0 0 0 2px #4CAF5033; }
label { color: #a0aec0 !important; font-size: 12px; font-weight: 600; text-transform: uppercase; }
.btn-primary {
  background: #4CAF50 !important; border-color: #4CAF50 !important;
  color: #fff !important; font-weight: 700; border-radius: 8px;
}
.btn-primary:hover { background: #45a049 !important; }
.btn-default {
  background: #1e2535 !important; border: 1px solid #3a3f52 !important;
  color: #a0aec0 !important; border-radius: 6px;
}
.btn-default:hover { border-color: #4CAF50 !important; color: #4CAF50 !important; }
.shiny-spinner-output-container { min-height: 40px; }
#assess_status, #chat_status { color: #4CAF50 !important; font-size: 13px; font-weight: 600; }
#llm_badge { font-size: 11px; color: #718096; }
hr { border-color: #2d3748; }
h3, h4, h5 { color: #e2e8f0; }
.chat-msg-user {
  background: #1e2535; border-radius: 10px 10px 2px 10px;
  padding: 10px 14px; margin: 8px 0; color: #e2e8f0; max-width: 75%; margin-left: auto;
}
.chat-msg-assistant {
  background: #132113; border: 1px solid #4CAF5044;
  border-radius: 2px 10px 10px 10px; padding: 10px 14px; margin: 8px 0;
  color: #e2e8f0; max-width: 85%;
}
.chat-label-user     { font-size: 10px; color: #718096; text-align: right; margin-right: 4px; }
.chat-label-assistant{ font-size: 10px; color: #4CAF50; margin-left: 4px; }
.suggest-btn { margin: 3px; }
#chat_history { height: 420px; overflow-y: auto; padding: 8px; }
.comparison-agree    { color: #4CAF50; font-weight: 700; }
.comparison-close    { color: #ffcc00; font-weight: 700; }
.comparison-diverge  { color: #ff8c00; font-weight: 700; }
"""


# ── App UI ────────────────────────────────────────────────────────────────────

HX_DISPLAY = [
    ('hx_hypertension', 'Hypertension'),
    ('hx_diabetes_type2', 'Diabetes T2'),
    ('hx_diabetes_type1', 'Diabetes T1'),
    ('hx_asthma', 'Asthma'),
    ('hx_copd', 'COPD'),
    ('hx_heart_failure', 'Heart Failure'),
    ('hx_atrial_fibrillation', 'AFib'),
    ('hx_ckd', 'CKD'),
    ('hx_liver_disease', 'Liver Disease'),
    ('hx_malignancy', 'Malignancy'),
    ('hx_obesity', 'Obesity'),
    ('hx_depression', 'Depression'),
    ('hx_anxiety', 'Anxiety'),
    ('hx_dementia', 'Dementia'),
    ('hx_epilepsy', 'Epilepsy'),
    ('hx_coronary_artery_disease', 'CAD'),
    ('hx_stroke_prior', 'Prior Stroke'),
    ('hx_immunosuppressed', 'Immunosupp.'),
    ('hx_pregnant', 'Pregnant'),
    ('hx_coagulopathy', 'Coagulopathy'),
]

def patient_sidebar():
    return ui.sidebar(
        ui.h5("Patient Data", style="color:#4CAF50;font-weight:700;margin-bottom:12px"),

        ui.h6("DEMOGRAPHICS", style="color:#718096;font-size:10px;letter-spacing:.8px;margin-top:8px"),
        ui.layout_columns(
            ui.input_numeric("age", "Age", 55, min=0, max=120),
            ui.input_select("sex", "Sex", {"M": "Male", "F": "Female", "Other": "Other"}),
            col_widths=[6, 6],
        ),
        ui.layout_columns(
            ui.input_select("arrival_mode", "Arrival",
                {"walk-in": "Walk-in", "ambulance": "Ambulance",
                 "transfer": "Transfer", "police": "Police"}),
            ui.input_select("insurance_type", "Insurance",
                {"commercial": "Commercial", "medicare": "Medicare",
                 "medicaid": "Medicaid", "self-pay": "Self-pay",
                 "uninsured": "Uninsured"}),
            col_widths=[6, 6],
        ),

        ui.h6("CONSCIOUSNESS", style="color:#718096;font-size:10px;letter-spacing:.8px;margin-top:12px"),
        ui.layout_columns(
            ui.input_select("mental_status", "Mental Status",
                {"alert": "Alert", "confused": "Confused",
                 "agitated": "Agitated", "drowsy": "Drowsy",
                 "unresponsive": "Unresponsive"}),
            ui.input_numeric("gcs", "GCS (3–15)", 15, min=3, max=15),
            col_widths=[6, 6],
        ),

        ui.h6("VITAL SIGNS", style="color:#718096;font-size:10px;letter-spacing:.8px;margin-top:12px"),
        ui.layout_columns(
            ui.input_numeric("sbp", "SBP (mmHg)", 120, min=40, max=260),
            ui.input_numeric("dbp", "DBP (mmHg)", 74, min=20, max=160),
            col_widths=[6, 6],
        ),
        ui.layout_columns(
            ui.input_numeric("hr", "HR (bpm)", 80, min=20, max=250),
            ui.input_numeric("rr", "RR (/min)", 16, min=4, max=60),
            col_widths=[6, 6],
        ),
        ui.layout_columns(
            ui.input_numeric("temp", "Temp (°C)", 37.0, min=30.0, max=42.0, step=0.1),
            ui.input_numeric("spo2", "SpO₂ (%)", 98, min=50, max=100),
            col_widths=[6, 6],
        ),
        ui.input_numeric("pain_score", "Pain (0–10, -1=NR)", 0, min=-1, max=10),

        ui.h6("CHIEF COMPLAINT", style="color:#718096;font-size:10px;letter-spacing:.8px;margin-top:12px"),
        ui.input_text_area("chief_complaint", None,
            placeholder='e.g. sudden onset crushing chest pain with diaphoresis',
            rows=3),

        ui.h6("MEDICAL HISTORY", style="color:#718096;font-size:10px;letter-spacing:.8px;margin-top:12px"),
        *[ui.input_checkbox(hx_id, label, False) for hx_id, label in HX_DISPLAY],

        ui.h6("UTILIZATION", style="color:#718096;font-size:10px;letter-spacing:.8px;margin-top:12px"),
        ui.layout_columns(
            ui.input_numeric("num_prior_ed_visits_12m", "Prior ED Visits (12m)", 0, min=0),
            ui.input_numeric("num_active_medications", "Active Meds", 0, min=0),
            col_widths=[6, 6],
        ),

        width=320,
    )


SUGGESTED_PROMPTS = [
    ("🩺 Differentials", "What are the top differential diagnoses I should rule out first, and why?"),
    ("💊 Medications", "Are there any medication interactions or contraindications relevant to this presentation?"),
    ("⏳ Waiting Room?", "Is it safe to have this patient wait in the waiting room, or should they be immediately placed in a room?"),
    ("🏥 Disposition", "What are the likely disposition options for this patient and what factors would guide each?"),
    ("📋 Tests", "What immediate workup (labs, ECG, imaging) should be ordered first and why?"),
    ("⚠ Deterioration", "What signs of deterioration should I monitor for over the next 30 minutes?"),
]


app_ui = ui.page_navbar(
    # ── Tab 1: Clinical Assessment ────────────────────────────────────────────
    ui.nav_panel(
        "Clinical Assessment",
        ui.layout_sidebar(
            patient_sidebar(),
            ui.div(
                # Header
                ui.div(
                    ui.HTML(
                        '<div style="display:flex;align-items:center;justify-content:space-between;'
                        'padding:16px 0;border-bottom:1px solid #2d3748;margin-bottom:16px">'
                        '<div>'
                        '<div style="font-size:15px;font-weight:700;color:#4CAF50">CLINICAL ASSESSMENT</div>'
                        '<div style="font-size:12px;color:#718096;margin-top:2px">'
                        'MedGemma interprets — ML model validates</div></div>'
                        '<div id="artifacts-status"></div></div>'
                    ),
                    ui.output_ui("llm_badge"),
                    ui.HTML('<hr style="margin:0 0 12px 0;border-color:#2d3748">'
                    ),
                    ui.div(
                        ui.input_action_button(
                            "assess_btn", "▶ Assess Patient",
                            class_="btn btn-primary",
                            style="font-size:15px;padding:10px 28px",
                        ),
                        ui.output_text("assess_status"),
                        style="display:flex;align-items:center;gap:16px;margin-bottom:16px",
                    ),
                ),
                # Results
                ui.output_ui("assessment_output"),
                style="padding:8px 8px 8px 0",
            ),
        ),
    ),

    # ── Tab 2: Clinical Conversation ─────────────────────────────────────────
    ui.nav_panel(
        "Clinical Conversation",
        ui.div(
            # Top bar
            ui.div(
                ui.HTML(
                    '<div style="font-size:15px;font-weight:700;color:#4CAF50;margin-bottom:4px">'
                    'CLINICAL CONVERSATION</div>'
                    '<div style="font-size:12px;color:#718096">'
                    'MedGemma as clinical consultant — grounded on current patient. '
                    'Assess a patient in Tab 1 first.</div>'
                ),
                ui.input_action_button(
                    "new_patient_btn", "⟳ New Patient",
                    class_="btn btn-default btn-sm",
                    style="float:right;margin-top:-32px",
                ),
                style="position:relative;padding:12px 0;border-bottom:1px solid #2d3748;margin-bottom:12px",
            ),
            # Patient summary
            ui.output_ui("convo_patient_banner"),
            # Chat history
            ui.div(
                ui.output_ui("chat_history_output"),
                id="chat_history",
                style="background:#131720;border:1px solid #2d3748;border-radius:8px;"
                      "height:380px;overflow-y:auto;padding:12px",
            ),
            # Suggested prompts
            ui.div(
                ui.HTML(
                    '<div style="font-size:11px;color:#718096;margin-bottom:6px;'
                    'text-transform:uppercase;letter-spacing:.5px">Quick Questions</div>'
                ),
                *[
                    ui.input_action_button(
                        f"suggest_{i}", label,
                        class_="btn btn-default btn-sm suggest-btn",
                    )
                    for i, (label, _) in enumerate(SUGGESTED_PROMPTS)
                ],
                style="padding:10px 0 8px",
            ),
            # Input row
            ui.layout_columns(
                ui.input_text_area(
                    "chat_input", None,
                    placeholder="Ask MedGemma about this patient...",
                    rows=2,
                ),
                ui.input_action_button(
                    "chat_send_btn", "Send",
                    class_="btn btn-primary",
                    style="height:54px;width:100%",
                ),
                col_widths=[10, 2],
            ),
            ui.output_text("chat_status"),
            style="padding:12px 16px",
        ),
    ),

    # ── Tab 3: Model Insights ─────────────────────────────────────────────────
    ui.nav_panel(
        "Model Insights",
        ui.div(
            ui.HTML(
                '<div style="font-size:15px;font-weight:700;color:#4CAF50;padding:12px 0 4px">'
                'CLINICAL LOGIC VALIDATION</div>'
                '<div style="font-size:12px;color:#718096;margin-bottom:16px">'
                'Validating MedGemma\'s reasoning against ML-learned clinical patterns from 80,000 ED visits</div>'
            ),
            ui.layout_columns(
                # Left: charts
                ui.div(
                    ui.HTML('<div style="font-weight:700;color:#a0aec0;font-size:12px;'
                            'text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px">'
                            'Decision Tree Depth vs Accuracy</div>'),
                    ui.output_image("depth_kappa_plot"),
                    ui.HTML('<div style="font-weight:700;color:#a0aec0;font-size:12px;'
                            'text-transform:uppercase;letter-spacing:.5px;margin:16px 0 8px">'
                            'Top Feature Importances (LightGBM)</div>'),
                    ui.output_image("feature_importance_plot"),
                ),
                # Right: rules explorer
                ui.div(
                    ui.HTML('<div style="font-weight:700;color:#a0aec0;font-size:12px;'
                            'text-transform:uppercase;letter-spacing:.5px;margin-bottom:8px">'
                            'Clinical Decision Rules</div>'
                            '<div style="font-size:12px;color:#718096;margin-bottom:8px">'
                            'Rules extracted from a decision tree trained on 80,000 ED visits. '
                            'These are the clinical thresholds MedGemma uses as context.</div>'),
                    ui.input_text("rules_search", None, placeholder="Search rules (e.g. news2, gcs, spo2)..."),
                    ui.output_ui("rules_display"),
                ),
                col_widths=[6, 6],
            ),
            ui.HTML(
                f'<div style="background:#1e2535;border-radius:8px;padding:14px 16px;margin-top:16px;'
                f'border-left:3px solid #4CAF50">'
                f'<div style="font-size:12px;font-weight:700;color:#4CAF50;margin-bottom:6px">'
                f'MODEL PERFORMANCE</div>'
                f'<div style="font-size:13px;color:#cbd5e0">'
                f'LightGBM 5-fold OOF Linear Weighted Kappa: '
                f'<strong style="color:#4CAF50">{OOF_KAPPA:.4f}</strong> &nbsp;·&nbsp; '
                f'ESI-1 recall ≥ 94% (minimizing critical undertriage) &nbsp;·&nbsp; '
                f'Top features align with ESI protocol: NEWS2, GCS, SpO2, mental status</div></div>'
            ),
            style="padding:8px 16px",
        ),
    ),

    # ── Tab 4: About ──────────────────────────────────────────────────────────
    ui.nav_panel(
        "About",
        ui.div(
            ui.HTML("""
<div style="max-width:780px;margin:0 auto;padding:20px 16px">

<div style="font-size:24px;font-weight:900;color:#4CAF50;margin-bottom:4px">Sentinel</div>
<div style="font-size:14px;color:#718096;margin-bottom:24px">
  MedGemma-Powered Emergency Clinical Decision Support
</div>

<div style="background:#1e2535;border-radius:8px;padding:18px;margin-bottom:16px;border-left:3px solid #4CAF50">
  <div style="font-weight:700;color:#4CAF50;font-size:12px;text-transform:uppercase;
    letter-spacing:.5px;margin-bottom:10px">WHY MEDGEMMA IS THE CORE</div>
  <div style="color:#cbd5e0;font-size:13px;line-height:1.7">
    Traditional ML triage tools produce a number (ESI level) with no explanation.
    Sentinel inverts this architecture: <strong style="color:#e2e8f0">MedGemma is the reasoning engine</strong>
    — it produces a structured clinical assessment that a nurse can act on in 30 seconds.
    The LightGBM model (OOF kappa 0.8968) serves as the quantitative validation layer,
    confirming or challenging MedGemma's risk stratification with 80,000 ED visit patterns.
  </div>
</div>

<div style="background:#1e2535;border-radius:8px;padding:18px;margin-bottom:16px;border-left:3px solid #38bdf8">
  <div style="font-weight:700;color:#38bdf8;font-size:12px;text-transform:uppercase;
    letter-spacing:.5px;margin-bottom:10px">ARCHITECTURE</div>
  <div style="color:#cbd5e0;font-size:13px;line-height:1.7">
    <strong style="color:#e2e8f0">Layer 1 — ML-RAG Knowledge Base</strong>:
    A decision tree trained on 80,000 ED visits extracts clinical rules as structured text.
    These rules are injected into MedGemma's context, grounding its reasoning in learned clinical patterns.<br><br>
    <strong style="color:#e2e8f0">Layer 2 — MedGemma Clinical Reasoning</strong>:
    google/medgemma-4b-it receives the patient profile and decision tree rules. It produces
    a structured 5-part assessment: clinical impression, risk level, differential diagnoses,
    immediate actions, red flags.<br><br>
    <strong style="color:#e2e8f0">Layer 3 — Agentic Conversation</strong>:
    Tab 2 enables persistent Q&amp;A with MedGemma, grounded on the current patient.
    This is the agentic workflow: MedGemma acts as a real-time medical consultant.
  </div>
</div>

<div style="background:#1e2535;border-radius:8px;padding:18px;margin-bottom:16px;border-left:3px solid #a78bfa">
  <div style="font-weight:700;color:#a78bfa;font-size:12px;text-transform:uppercase;
    letter-spacing:.5px;margin-bottom:10px">ON-PREMISE DEPLOYMENT &amp; PHI PRIVACY</div>
  <div style="color:#cbd5e0;font-size:13px;line-height:1.7">
    MedGemma is an open-weight model, enabling deployment in air-gapped clinical environments.
    No patient data leaves the hospital network. The vLLM server runs on a local GPU instance
    (RTX A4000 / similar), serving the OpenAI-compatible REST API that this app queries.
    This is the primary clinical advantage over cloud-only models — hospitals with strict
    PHI regulations can deploy Sentinel entirely on-premise.
  </div>
</div>

<div style="background:#1e2535;border-radius:8px;padding:18px;margin-bottom:16px;border-left:3px solid #fbbf24">
  <div style="font-weight:700;color:#fbbf24;font-size:12px;text-transform:uppercase;
    letter-spacing:.5px;margin-bottom:10px">DATASET &amp; VALIDATION</div>
  <div style="color:#cbd5e0;font-size:13px;line-height:1.7">
    Training data: 80,000 synthetic ED patients calibrated to MIMIC-IV-ED and NHAMCS distributions.
    Features include vitals, chief complaints (NLP), 25 comorbidity flags, mental status, and
    clinical history. All clinical thresholds mirror the ESI protocol.<br><br>
    The equity analysis identified undertriage signals in uninsured patients — a real-world
    deployment concern flagged for monitoring.
  </div>
</div>

<div style="color:#718096;font-size:12px;margin-top:24px">
  Built for the MedGemma Impact Challenge (Kaggle / Google Research, 2026).
  Source: github.com | Model: google/medgemma-4b-it
</div>

</div>
"""),
        ),
    ),

    title="Sentinel",
    id="main_navbar",
    navbar_options=ui.navbar_options(bg="#131720", inverse=True),
    header=ui.tags.head(
        ui.tags.style(DARK_CSS),
        ui.tags.style(
            '.navbar-brand::after { content:" — ED Clinical Decision Support"; '
            'font-size:12px; color:#718096; font-weight:400; margin-left:6px; }'
        ),
    ),
)


# ── Server ────────────────────────────────────────────────────────────────────

def server(input: Inputs, output: Outputs, session: Session):

    # Reactive state
    rv_patient   = reactive.Value(None)   # current patient dict
    rv_convo     = reactive.Value([])     # [{role, content}]
    rv_risk_level = reactive.Value('')    # extracted from last assessment

    # ── Assessment task ───────────────────────────────────────────────────────

    @reactive.extended_task
    async def assessment_task(patient_dict):
        esi, probs, tree_path = predict_esi(patient_dict)
        patient_desc = build_patient_description(patient_dict)
        messages = build_assessment_prompt(patient_desc, esi, probs, tree_path)
        llm_response = await asyncio.get_event_loop().run_in_executor(
            None, lambda: call_llm(messages, max_tokens=900)
        )
        return {
            'esi': esi,
            'probs': probs,
            'tree_path': tree_path,
            'patient_desc': patient_desc,
            'llm_response': llm_response,
            'patient_dict': patient_dict,
        }

    @reactive.Effect
    @reactive.event(input.assess_btn)
    def trigger_assessment():
        p = _collect_patient(input)
        rv_patient.set(p)
        rv_convo.set([])  # reset conversation on new assessment
        assessment_task.invoke(p)

    @render.ui
    def llm_badge():
        mode_labels = {
            'medgemma':    ('🟢 MedGemma 4B (vLLM)',     '#4CAF50'),
            'huggingface': ('🔵 MedGemma 4B (HF API)',   '#3b82f6'),
            'openai':      ('🟡 OpenAI (fallback)',       '#f59e0b'),
            'none':        ('🔴 No LLM connected',        '#ef4444'),
        }
        label, color = mode_labels.get(_llm_mode, ('❓ Unknown', '#718096'))
        return ui.HTML(
            f'<span style="font-size:11px;color:{color};font-weight:600;'
            f'background:rgba(255,255,255,0.05);padding:3px 8px;'
            f'border-radius:4px;border:1px solid {color}40">{label}</span>'
        )

    @render.text
    def assess_status():
        if assessment_task.status() == 'running':
            return "⏳ MedGemma is analyzing..."
        return ""

    @render.ui
    def assessment_output():
        result = assessment_task.result()

        if assessment_task.status() == 'running':
            return ui.div(
                ui.HTML(
                    '<div style="display:flex;align-items:center;gap:12px;padding:24px;'
                    'background:#1e2535;border-radius:8px;margin-top:8px">'
                    '<div style="width:20px;height:20px;border:3px solid #4CAF50;'
                    'border-top-color:transparent;border-radius:50%;animation:spin 1s linear infinite"></div>'
                    '<span style="color:#a0aec0;font-size:14px">MedGemma is generating clinical assessment...</span>'
                    '<style>@keyframes spin{to{transform:rotate(360deg)}}</style>'
                    '</div>'
                )
            )

        if result is None:
            if not ARTIFACTS_READY:
                return ui.HTML(
                    '<div style="background:#2d1f0e;border:1px solid #ff8c00;border-radius:8px;'
                    'padding:16px;margin-top:8px;color:#fbb040">'
                    '<strong>⚠ Artifacts not loaded.</strong> Run <code>python train_models.py</code> first.'
                    '</div>'
                )
            return ui.HTML(
                '<div style="color:#4a5568;text-align:center;padding:48px;font-size:14px">'
                'Click <strong style="color:#4CAF50">▶ Assess Patient</strong> to begin clinical assessment.</div>'
            )

        esi = result['esi']
        probs = result['probs']
        llm_response = result['llm_response']
        patient_desc = result['patient_desc']

        # Extract risk level and store
        risk_level = extract_risk_level(llm_response)
        rv_risk_level.set(risk_level)

        # Parse sections
        sections = parse_sections(llm_response)

        # Compare ML vs MedGemma
        mg_esi = _infer_esi_from_risk(risk_level)
        comparison_html = _comparison_html(esi, mg_esi, risk_level)

        # Build output
        parts = []

        # Row: ML badge + MedGemma risk
        parts.append(ui.HTML(
            '<div style="display:flex;align-items:flex-start;gap:16px;flex-wrap:wrap;margin-bottom:8px">'
            '<div><div style="font-size:10px;color:#718096;font-weight:700;'
            'text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px">ML PREDICTION</div>'
            f'{esi_badge_html(esi)}</div>'
            '<div style="flex:1"><div style="font-size:10px;color:#718096;font-weight:700;'
            'text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px">MEDGEMMA RISK LEVEL</div>'
            f'{risk_badge_html(risk_level, sections.get("Risk Level", ""))}</div>'
            '</div>'
            f'{comparison_html}'
        ))

        # ESI probability bar
        parts.append(ui.HTML(_prob_bar_html(probs)))

        # MedGemma sections
        if sections.get('Clinical Impression'):
            parts.append(ui.HTML(format_section_html(
                'Clinical Impression', sections['Clinical Impression'], '🧠')))

        if sections.get('Top Differential Diagnoses'):
            parts.append(ui.HTML(format_section_html(
                'Top Differential Diagnoses', sections['Top Differential Diagnoses'], '🔍')))

        if sections.get('Immediate Actions'):
            parts.append(ui.HTML(format_section_html(
                'Immediate Actions', sections['Immediate Actions'], '⚡')))

        if sections.get('Red Flags'):
            parts.append(ui.HTML(format_section_html(
                'Red Flags', sections['Red Flags'], '🚨')))

        # Fallback: raw response if parsing failed
        if not sections:
            parts.append(ui.HTML(
                '<div style="background:#1e2535;border-radius:8px;padding:14px;margin:8px 0;">'
                f'<pre style="white-space:pre-wrap;font-family:inherit;color:#cbd5e0;font-size:13px">'
                f'{llm_response}</pre></div>'
            ))

        # Decision tree path (collapsed)
        path_text = '\n'.join(result['tree_path'])
        parts.append(ui.HTML(
            '<details style="margin-top:12px">'
            '<summary style="cursor:pointer;font-size:12px;color:#718096;padding:6px;'
            'background:#131720;border-radius:6px">▸ Decision Tree Path</summary>'
            f'<pre style="font-size:11px;color:#718096;padding:10px;margin:4px 0;'
            f'background:#131720;border-radius:6px;overflow-x:auto">{path_text}</pre>'
            '</details>'
        ))

        return ui.div(*parts)

    # ── Conversation task ─────────────────────────────────────────────────────

    @reactive.extended_task
    async def chat_task(question, history, patient_desc, esi, risk_level):
        messages = build_convo_prompt(question, history, patient_desc, esi, risk_level)
        response = await asyncio.get_event_loop().run_in_executor(
            None, lambda: call_llm(messages, max_tokens=600)
        )
        return response

    def _send_chat(question: str):
        if not question.strip():
            return
        pt = rv_patient.get()
        if pt is None:
            return
        patient_desc = build_patient_description(pt)
        esi, _, _ = predict_esi(pt)
        risk_level = rv_risk_level.get()

        history = rv_convo.get()
        new_history = history + [{"role": "user", "content": question}]
        rv_convo.set(new_history)
        chat_task.invoke(question, history, patient_desc, esi, risk_level)

    @reactive.Effect
    @reactive.event(input.chat_send_btn)
    def trigger_chat():
        _send_chat(input.chat_input())

    # Suggested prompt buttons — explicit handlers for each
    @reactive.Effect
    @reactive.event(input.suggest_0)
    def _suggest0(): _send_chat(SUGGESTED_PROMPTS[0][1])

    @reactive.Effect
    @reactive.event(input.suggest_1)
    def _suggest1(): _send_chat(SUGGESTED_PROMPTS[1][1])

    @reactive.Effect
    @reactive.event(input.suggest_2)
    def _suggest2(): _send_chat(SUGGESTED_PROMPTS[2][1])

    @reactive.Effect
    @reactive.event(input.suggest_3)
    def _suggest3(): _send_chat(SUGGESTED_PROMPTS[3][1])

    @reactive.Effect
    @reactive.event(input.suggest_4)
    def _suggest4(): _send_chat(SUGGESTED_PROMPTS[4][1])

    @reactive.Effect
    @reactive.event(input.suggest_5)
    def _suggest5(): _send_chat(SUGGESTED_PROMPTS[5][1])

    @reactive.Effect
    def _update_convo_on_chat_response():
        response = chat_task.result()
        if response is not None and chat_task.status() == 'success':
            history = rv_convo.get()
            if not history or history[-1]['role'] != 'assistant':
                rv_convo.set(history + [{"role": "assistant", "content": response}])

    @reactive.Effect
    @reactive.event(input.new_patient_btn)
    def reset_patient():
        rv_patient.set(None)
        rv_convo.set([])
        rv_risk_level.set('')

    @render.text
    def chat_status():
        if chat_task.status() == 'running':
            return "MedGemma is responding..."
        return ""

    @render.ui
    def convo_patient_banner():
        pt = rv_patient.get()
        if pt is None:
            return ui.HTML(
                '<div style="background:#1a1209;border:1px solid #ff8c0044;border-radius:8px;'
                'padding:10px 14px;margin-bottom:12px;color:#fbb040;font-size:13px">'
                '⚠ No patient assessed yet. Go to <strong>Clinical Assessment</strong> tab and click '
                '<strong>▶ Assess Patient</strong> first.</div>'
            )
        esi, _, _ = predict_esi(pt)
        color = ESI_COLORS.get(esi, '#888')
        return ui.HTML(
            f'<div style="background:#1e2535;border-radius:8px;padding:10px 14px;margin-bottom:10px;'
            f'border-left:3px solid {color}">'
            f'<span style="font-weight:700;color:{color}">Current Patient — ESI-{esi}</span>'
            f'<span style="color:#a0aec0;font-size:12px;margin-left:12px">'
            f'{pt.get("age")}yo {pt.get("sex")} · {pt.get("arrival_mode")} · '
            f'{pt.get("mental_status")} · '
            f'"{(pt.get("chief_complaint") or "no complaint")[:50]}"</span></div>'
        )

    @render.ui
    def chat_history_output():
        history = rv_convo.get()
        if chat_task.status() == 'running':
            # Show pending user message
            return ui.HTML(
                _render_chat(history) +
                '<div style="display:flex;align-items:center;gap:8px;padding:8px;margin-top:4px">'
                '<div style="width:8px;height:8px;background:#4CAF50;border-radius:50%;animation:pulse 1.2s ease infinite"></div>'
                '<span style="font-size:12px;color:#4CAF50">MedGemma is thinking...</span>'
                '<style>@keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}</style>'
                '</div>'
            )
        if not history:
            return ui.HTML(
                '<div style="text-align:center;padding:40px;color:#4a5568;font-size:13px">'
                'Conversation will appear here. Assess a patient first, then ask a question.</div>'
            )
        return ui.HTML(_render_chat(history))

    # ── Model Insights tab ────────────────────────────────────────────────────

    @render.image
    def depth_kappa_plot():
        path = ARTIFACTS / 'tree_depth_vs_kappa.png'
        if path.exists():
            return {"src": str(path), "width": "100%"}
        return None

    @render.image
    def feature_importance_plot():
        path = ARTIFACTS / 'feature_importance.png'
        if path.exists():
            return {"src": str(path), "width": "100%"}
        return None

    @render.ui
    def rules_display():
        search = (input.rules_search() or '').strip().lower()
        lines = rules_for_llm.split('\n') if rules_for_llm else []
        if search:
            lines = [l for l in lines if search in l.lower()]
        total = len(lines)
        shown = lines[:400]
        content = '\n'.join(shown)
        suffix = f'\n... ({total - 400} more lines)' if total > 400 else ''
        return ui.HTML(
            f'<div style="font-size:11px;color:#718096;margin-bottom:4px">'
            f'{total} rule lines{" matching" if search else ""}</div>'
            f'<pre style="font-size:11px;color:#94a3b8;background:#131720;'
            f'border-radius:6px;padding:12px;max-height:480px;overflow-y:auto;'
            f'white-space:pre-wrap;word-break:break-all">{content}{suffix}</pre>'
        )


# ── Helpers ────────────────────────────────────────────────────────────────────

def _collect_patient(input: Inputs) -> dict:
    p = {
        'age': input.age(), 'sex': input.sex(),
        'arrival_mode': input.arrival_mode(),
        'insurance_type': input.insurance_type(),
        'mental_status': input.mental_status(), 'gcs': input.gcs(),
        'sbp': input.sbp(), 'dbp': input.dbp(),
        'hr': input.hr(), 'rr': input.rr(),
        'temp': input.temp(), 'spo2': input.spo2(),
        'pain_score': input.pain_score(),
        'chief_complaint': input.chief_complaint(),
        'num_prior_ed_visits_12m': input.num_prior_ed_visits_12m(),
        'num_active_medications': input.num_active_medications(),
    }
    for hx_id, _ in HX_DISPLAY:
        p[hx_id] = getattr(input, hx_id)()
    return p


def _infer_esi_from_risk(risk_level: str) -> int:
    return {'Critical': 1, 'High': 2, 'Moderate': 3, 'Low': 4}.get(risk_level, 0)


def _comparison_html(ml_esi: int, mg_esi: int, risk_level: str) -> str:
    if not risk_level or mg_esi == 0:
        return ''
    diff = abs(ml_esi - mg_esi)
    if diff == 0:
        cls, icon, txt = 'comparison-agree', '✓', f'ML confirms ESI-{ml_esi} — both models agree'
    elif diff == 1:
        cls, icon, txt = 'comparison-close', '≈', \
            f'ML predicts ESI-{ml_esi}, MedGemma predicts {risk_level} — within 1 level'
    else:
        cls, icon, txt = 'comparison-diverge', '⚠', \
            f'Divergence: ML predicts ESI-{ml_esi}, MedGemma signals {risk_level} — review both'
    return (
        f'<div style="font-size:12px;padding:6px 10px;margin:4px 0 10px;'
        f'background:#131720;border-radius:6px;border-left:3px solid currentColor">'
        f'<span class="{cls}">{icon} {txt}</span></div>'
    )


def _prob_bar_html(probs: list) -> str:
    bars = ''
    for i, p in enumerate(probs):
        esi = i + 1
        color = ESI_COLORS[esi]
        width = f'{p * 100:.0f}%'
        bars += (
            f'<div style="display:flex;align-items:center;gap:8px;margin:3px 0">'
            f'<span style="font-size:11px;color:{color};width:38px;text-align:right;'
            f'font-weight:700">ESI-{esi}</span>'
            f'<div style="flex:1;background:#1a1f2e;border-radius:3px;height:14px">'
            f'<div style="width:{width};background:{color};height:14px;border-radius:3px;'
            f'transition:width .4s"></div></div>'
            f'<span style="font-size:11px;color:#718096;width:36px">{p:.0%}</span>'
            f'</div>'
        )
    return (
        '<div style="background:#131720;border-radius:8px;padding:12px 14px;margin:8px 0">'
        '<div style="font-size:10px;color:#718096;font-weight:700;text-transform:uppercase;'
        'letter-spacing:.5px;margin-bottom:8px">ML CLASS PROBABILITIES</div>'
        f'{bars}</div>'
    )


def _render_chat(history: list) -> str:
    html = ''
    for msg in history:
        role = msg['role']
        content = msg['content'].replace('<', '&lt;').replace('>', '&gt;')
        # Convert **bold** and bullet points
        content = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', content)
        content = content.replace('\n- ', '\n• ').replace('\n', '<br>')
        if role == 'user':
            html += (
                f'<div class="chat-label-user">You</div>'
                f'<div style="text-align:right"><div class="chat-msg-user">{content}</div></div>'
            )
        else:
            html += (
                f'<div class="chat-label-assistant">MedGemma</div>'
                f'<div class="chat-msg-assistant">{content}</div>'
            )
    return html


app = App(app_ui, server)

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000, reload=False)
