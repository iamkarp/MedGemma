"""
Sentinel — MedGemma Local Demo
Runs google/medgemma-4b-it locally via HuggingFace transformers (MPS / CPU).
Used for: video demo, competition code submission, local development.

For the deployed app (shinyapps.io), MedGemma is served via vLLM and accessed
through an OpenAI-compatible REST API (MEDGEMMA_API_URL env var).

Usage:
    python demo_medgemma.py
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from huggingface_hub import login

HF_TOKEN = os.getenv("HF_TOKEN", "")
MODEL_ID  = "google/medgemma-4b-it"

# ── Patient archetypes for demo ───────────────────────────────────────────────

DEMO_CASES = [
    {
        "label": "ESI-1: Critical — Unresponsive Elderly",
        "profile": (
            "78yo male. Arrived by ambulance unresponsive.\n"
            "Mental status: unresponsive  |  GCS: 6\n"
            "Vitals: HR 134  |  BP 76/48 mmHg  |  RR 32/min\n"
            "        Temp 39.9°C  |  SpO2 81%  |  Pain: 10/10\n"
            "NEWS2: 17  |  Shock index: 1.76\n"
            'Chief complaint: "unresponsive with respiratory distress, acute onset"\n'
            "PMH: heart failure, COPD, coagulopathy"
        ),
        "tree_path": [
            "  news2_score = 17.00 > 5.50 →",
            "  gcs_total = 6.00 ≤ 8.50 →",
            "  → PREDICT ESI-1 (confidence 94.2%)",
        ],
        "ml_esi": 1,
        "ml_probs": "ESI-1: 94%  ESI-2: 5%",
    },
    {
        "label": "ESI-2: Emergent — Chest Pain / Possible STEMI",
        "profile": (
            "54yo female. Walk-in.\n"
            "Mental status: alert  |  GCS: 15\n"
            "Vitals: HR 118  |  BP 94/60 mmHg  |  RR 26/min\n"
            "        Temp 37.1°C  |  SpO2 91%  |  Pain: 9/10\n"
            "NEWS2: 9  |  Shock index: 1.26\n"
            'Chief complaint: "sudden onset crushing chest pain with diaphoresis, '
            'radiating to left arm, onset 45 minutes ago"\n'
            "PMH: no cardiac history, hypertension"
        ),
        "tree_path": [
            "  news2_score = 9.00 > 5.50 →",
            "  gcs_total = 15.00 > 8.50 →",
            "  systolic_bp = 94.00 ≤ 110.00 →",
            "  spo2 = 91.00 ≤ 93.50 →",
            "  → PREDICT ESI-2 (confidence 81.4%)",
        ],
        "ml_esi": 2,
        "ml_probs": "ESI-1: 8%  ESI-2: 81%  ESI-3: 11%",
    },
    {
        "label": "ESI-3: Urgent — Moderate Acute Illness",
        "profile": (
            "45yo male. Walk-in.\n"
            "Mental status: alert  |  GCS: 15\n"
            "Vitals: HR 96  |  BP 142/88 mmHg  |  RR 19/min\n"
            "        Temp 38.8°C  |  SpO2 96%  |  Pain: 7/10\n"
            "NEWS2: 3  |  Shock index: 0.68\n"
            'Chief complaint: "three days of worsening right lower abdominal pain, nausea, fever"\n'
            "PMH: hypertension, CAD, atrial fibrillation"
        ),
        "tree_path": [
            "  news2_score = 3.00 ≤ 5.50 →",
            "  pain_score_clean = 7.00 > 4.50 →",
            "  mental_status_encoded = 4.00 > 3.50 →",
            "  temperature_c = 38.80 > 38.05 →",
            "  → PREDICT ESI-3 (confidence 72.1%)",
        ],
        "ml_esi": 3,
        "ml_probs": "ESI-2: 18%  ESI-3: 72%  ESI-4: 10%",
    },
    {
        "label": "ESI-4: Less Urgent — Minor Injury",
        "profile": (
            "22yo female. Walk-in.\n"
            "Mental status: alert  |  GCS: 15\n"
            "Vitals: HR 76  |  BP 118/72 mmHg  |  RR 15/min\n"
            "        Temp 36.8°C  |  SpO2 99%  |  Pain: 3/10\n"
            "NEWS2: 0  |  Shock index: 0.64\n"
            'Chief complaint: "mild ankle sprain from walking, no swelling, ambulatory"\n'
            "PMH: none"
        ),
        "tree_path": [
            "  news2_score = 0.00 ≤ 5.50 →",
            "  pain_score_clean = 3.00 ≤ 4.50 →",
            "  spo2 = 99.00 > 97.35 →",
            "  → PREDICT ESI-4 (confidence 78.3%)",
        ],
        "ml_esi": 4,
        "ml_probs": "ESI-3: 12%  ESI-4: 78%  ESI-5: 10%",
    },
]

# ── Sentinel Assessment Prompt ────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are MedGemma, a medical AI trained on clinical literature and biomedical text, "
    "assisting an emergency department triage nurse. You are the primary clinical reasoning "
    "engine — not just a summary writer. Provide precise, actionable guidance grounded in "
    "emergency medicine evidence. Be concise and specific."
)

ASSESSMENT_TEMPLATE = """\
Patient presentation:
{profile}

ML model results (trained on 80,000 ED visits):
- Predicted ESI Level: {ml_esi}
- Class probabilities: {ml_probs}
- Decision path:
{path_text}

Provide a structured clinical assessment using EXACTLY this format:

**Clinical Impression**: [2-3 sentences interpreting this presentation]

**Risk Level**: [Critical / High / Moderate / Low] — [one sentence justification]

**Top Differential Diagnoses**:
- [Condition 1] — [urgency note]
- [Condition 2] — [urgency note]
- [Condition 3] — [urgency note]

**Immediate Actions**:
- [Action 1 — specific and actionable for triage nurse]
- [Action 2]
- [Action 3]

**Red Flags**:
- [Specific deterioration sign]
- [Specific sign]
- [Specific sign if applicable]\
"""


def load_model():
    print(f"Logging in to HuggingFace...")
    login(token=HF_TOKEN)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=device,
    )
    print("Model loaded.\n")
    return tokenizer, model, device


def generate_assessment(tokenizer, model, device, case: dict) -> str:
    path_text = '\n'.join(case['tree_path'])
    user_content = ASSESSMENT_TEMPLATE.format(
        profile=case['profile'],
        ml_esi=case['ml_esi'],
        ml_probs=case['ml_probs'],
        path_text=path_text,
    )
    messages = [
        {"role": "user", "content": SYSTEM_PROMPT + "\n\n" + user_content}
    ]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=600,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def demo_conversation(tokenizer, model, device, case: dict):
    """Demo the conversation feature (Tab 2 equivalent)."""
    path_text = '\n'.join(case['tree_path'])
    questions = [
        "What immediate workup should I order and in what priority?",
        "Is this patient safe to wait in the waiting room while we process them?",
    ]

    system = SYSTEM_PROMPT
    history = [
        {
            "role": "user",
            "content": (
                f"I am currently evaluating this patient:\n{case['profile']}\n\n"
                f"Initial assessment: ESI-{case['ml_esi']}."
            )
        },
        {
            "role": "assistant",
            "content": "Understood. I have reviewed this patient's presentation and am ready to advise."
        }
    ]

    for question in questions:
        print(f"\n  Nurse: {question}")
        messages = [{"role": "user", "content": system}] + history + [
            {"role": "user", "content": question}
        ]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(formatted, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=300, do_sample=False,
                temperature=1.0, pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        print(f"\n  MedGemma: {response}")
        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": response}
        ]


if __name__ == "__main__":
    tokenizer, model, device = load_model()

    for case in DEMO_CASES:
        print("=" * 70)
        print(f"CASE: {case['label']}")
        print("=" * 70)
        print(f"Patient:\n{case['profile']}\n")

        print("─── SENTINEL ASSESSMENT ───────────────────────────────────────")
        assessment = generate_assessment(tokenizer, model, device, case)
        print(assessment)

        if case['ml_esi'] in [1, 2]:  # Demo conversation for critical cases
            print("\n─── CLINICAL CONVERSATION DEMO ────────────────────────────────")
            demo_conversation(tokenizer, model, device, case)

        print()
