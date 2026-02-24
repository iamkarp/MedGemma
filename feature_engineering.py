"""
Sentinel — Feature Engineering Module
Standalone feature engineering pipeline for ED triage prediction.
Reused from triagegeist with artifact-saving support for app inference.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ── Constants ─────────────────────────────────────────────────────────────────

HX_COLS = [
    'hx_hypertension', 'hx_diabetes_type2', 'hx_diabetes_type1', 'hx_asthma',
    'hx_copd', 'hx_heart_failure', 'hx_atrial_fibrillation', 'hx_ckd',
    'hx_liver_disease', 'hx_malignancy', 'hx_obesity', 'hx_depression',
    'hx_anxiety', 'hx_dementia', 'hx_epilepsy', 'hx_hypothyroidism',
    'hx_hyperthyroidism', 'hx_hiv', 'hx_coagulopathy', 'hx_immunosuppressed',
    'hx_pregnant', 'hx_substance_use_disorder', 'hx_coronary_artery_disease',
    'hx_stroke_prior', 'hx_peripheral_vascular_disease',
]

IMPUTE_COLS = [
    'systolic_bp', 'diastolic_bp', 'mean_arterial_pressure',
    'pulse_pressure', 'heart_rate', 'respiratory_rate',
    'temperature_c', 'spo2', 'pain_score_clean',
]

CATEGORICAL_COLS = [
    'arrival_mode', 'sex', 'insurance_type', 'age_group',
    'shift', 'arrival_season', 'transport_origin', 'language',
]

NLP_GROUPS = {
    'kw_critical_life': (
        r'shock|arrest|unconscious|unresponsive|\bcpr\b|resuscitat|apnea'
    ),
    'kw_high_acuity': (
        r'\bacute\b|severe|worst|sudden onset|chest pain|shortness of breath|'
        r'\bsob\b|difficulty breathing|stroke|seizure|altered|syncope|'
        r'overdose|trauma|accident|\bmva\b|stab|gunshot'
    ),
    'kw_moderate_acuity': (
        r'\bpain\b|fever|vomit|nausea|headache|abdominal|back pain|'
        r'infection|swelling|injury|laceration|fracture'
    ),
    'kw_low_acuity': (
        r'\bmild\b|minor|routine|chronic|follow.?up|prescription|refill|'
        r'\brash\b|\bcold\b|\bflu\b|sore throat|ear pain|dental'
    ),
    'kw_time_sensitive': (
        r'stemi|sepsis|anaphylaxis|pulmonary embolism|aortic|'
        r'meningitis|eclampsia|testicular torsion'
    ),
}

MS_MAP = {'unresponsive': 0, 'drowsy': 1, 'agitated': 2, 'confused': 3, 'alert': 4}

TREE_FEATURES = [
    'news2_score', 'gcs_total', 'mental_status_encoded', 'spo2',
    'respiratory_rate', 'systolic_bp', 'heart_rate', 'temperature_c',
    'pain_score_clean', 'shock_index', 'shock_index_high', 'spo2_critical',
    'rr_high', 'sbp_hypotensive', 'gcs_severe', 'news2_high',
    'kw_any_critical', 'pain_not_recorded',
]

LGBM_FEATURES = TREE_FEATURES + [
    'gcs_moderate', 'spo2_concerning', 'rr_low', 'sbp_hypertensive',
    'hr_tachy', 'hr_brady', 'temp_fever', 'temp_hypothermia',
    'pain_severe', 'news2_medium', 'map_critical', 'mean_arterial_pressure',
    'pulse_pressure', 'diastolic_bp',
    'mental_status_unres', 'mental_status_alert',
    'bp_missing', 'rr_missing', 'temp_missing', 'spo2_missing', 'vitals_missing_count',
    'kw_critical_life', 'kw_high_acuity', 'kw_moderate_acuity', 'kw_low_acuity',
    'kw_time_sensitive', 'kw_severity_score', 'kw_any_low_acuity', 'chief_complaint_len',
    'comorbidity_count', 'high_comorbidity',
    'age', 'bmi', 'num_prior_ed_visits_12m', 'num_prior_admissions_12m',
    'num_active_medications', 'num_comorbidities',
    'arrival_mode_enc', 'sex_enc', 'insurance_type_enc', 'age_group_enc',
    'shift_enc', 'arrival_season_enc', 'transport_origin_enc', 'language_enc',
    'site_id_freq', 'triage_nurse_id_freq',
] + HX_COLS


# ── NEWS2 computation ─────────────────────────────────────────────────────────

def compute_news2(rr: float, spo2: float, temp: float, sbp: float,
                  hr: float, gcs_total: int) -> int:
    """
    Compute NEWS2 score (0–17) from individual vital signs.
    Assumes Scale 1 SpO2 (no target range); supplemental O2 assumed absent.
    """
    score = 0

    # Respiratory rate
    if rr <= 8:       score += 3
    elif rr <= 11:    score += 1
    elif rr <= 20:    score += 0
    elif rr <= 24:    score += 2
    else:             score += 3

    # SpO2 (Scale 1 — standard)
    if spo2 <= 91:    score += 3
    elif spo2 <= 93:  score += 2
    elif spo2 <= 95:  score += 1

    # Temperature
    if temp <= 35.0:   score += 3
    elif temp <= 36.0: score += 1
    elif temp <= 38.0: score += 0
    elif temp <= 39.0: score += 1
    else:              score += 2

    # Systolic BP
    if sbp <= 90:      score += 3
    elif sbp <= 100:   score += 2
    elif sbp <= 110:   score += 1
    elif sbp <= 219:   score += 0
    else:              score += 3

    # Heart rate
    if hr <= 40:       score += 3
    elif hr <= 50:     score += 1
    elif hr <= 90:     score += 0
    elif hr <= 110:    score += 1
    elif hr <= 130:    score += 2
    else:              score += 3

    # Level of consciousness (AVPU — any impairment of GCS 15 = not Alert)
    if gcs_total < 15: score += 3

    return int(score)


# ── Main engineering pipeline ──────────────────────────────────────────────────

def engineer_features(df, train_medians=None, label_encoders=None, is_train=True):
    """
    Full feature engineering pipeline.
    - is_train=True : fit medians + label_encoders, return them
    - is_train=False: apply pre-fit medians + label_encoders
    Returns: (engineered_df, train_medians, label_encoders)
    """
    df = df.copy()
    ph_cols = [c for c in df.columns if c.startswith('hx_')]

    # Pain score recoding
    df['pain_not_recorded'] = (df['pain_score'] == -1).astype(int)
    df['pain_score_clean'] = df['pain_score'].replace(-1, np.nan)

    # Missingness indicators
    df['bp_missing']   = df['systolic_bp'].isna().astype(int)
    df['rr_missing']   = df['respiratory_rate'].isna().astype(int)
    df['temp_missing'] = df['temperature_c'].isna().astype(int)
    df['spo2_missing'] = df['spo2'].isna().astype(int)
    df['vitals_missing_count'] = (
        df['bp_missing'] + df['rr_missing'] + df['temp_missing'] + df['spo2_missing']
    )

    # Imputation
    if is_train:
        train_medians = {col: df[col].median() for col in IMPUTE_COLS if col in df.columns}
    for col in IMPUTE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(train_medians[col])

    # Clinical threshold flags (ESI handbook criteria)
    df['gcs_severe']       = (df['gcs_total'] < 9).astype(int)
    df['gcs_moderate']     = ((df['gcs_total'] >= 9) & (df['gcs_total'] < 13)).astype(int)
    df['spo2_critical']    = (df['spo2'] < 90).astype(int)
    df['spo2_concerning']  = ((df['spo2'] >= 90) & (df['spo2'] < 94)).astype(int)
    df['rr_high']          = (df['respiratory_rate'] > 25).astype(int)
    df['rr_low']           = (df['respiratory_rate'] < 8).astype(int)
    df['sbp_hypotensive']  = (df['systolic_bp'] < 90).astype(int)
    df['sbp_hypertensive'] = (df['systolic_bp'] > 180).astype(int)
    df['hr_tachy']         = (df['heart_rate'] > 100).astype(int)
    df['hr_brady']         = (df['heart_rate'] < 50).astype(int)
    df['temp_fever']       = (df['temperature_c'] > 38.3).astype(int)
    df['temp_hypothermia'] = (df['temperature_c'] < 36.0).astype(int)
    df['pain_severe']      = (df['pain_score_clean'] >= 8).astype(int)
    df['news2_high']       = (df['news2_score'] >= 7).astype(int)
    df['news2_medium']     = ((df['news2_score'] >= 5) & (df['news2_score'] < 7)).astype(int)
    df['shock_index_high'] = (df['shock_index'] >= 1.0).astype(int)
    df['map_critical']     = (df['mean_arterial_pressure'] < 65).astype(int)

    # Mental status encoding
    df['mental_status_encoded'] = (
        df['mental_status_triage'].str.lower().map(MS_MAP).fillna(4).astype(int)
    )
    df['mental_status_unres']  = (df['mental_status_encoded'] == 0).astype(int)
    df['mental_status_alert']  = (df['mental_status_encoded'] == 4).astype(int)

    # Comorbidity burden
    df['comorbidity_count'] = df[ph_cols].fillna(0).sum(axis=1)
    df['high_comorbidity']  = (df['comorbidity_count'] >= 5).astype(int)

    # NLP keyword features
    text = df['chief_complaint_raw'].fillna('').str.lower()
    for name, pattern in NLP_GROUPS.items():
        df[name] = text.str.contains(pattern, regex=True, na=False).astype(int)

    df['kw_severity_score'] = (
        df['kw_critical_life'] * 3 + df['kw_high_acuity'] * 2 +
        df['kw_time_sensitive'] * 3 + df['kw_moderate_acuity'] * 1 -
        df['kw_low_acuity'] * 2
    )
    df['kw_any_critical']   = ((df['kw_critical_life'] + df['kw_time_sensitive']) > 0).astype(int)
    df['kw_any_low_acuity'] = (df['kw_low_acuity'] > 0).astype(int)
    df['chief_complaint_len'] = df['chief_complaint_raw'].fillna('').str.len()

    # Categorical label encoding
    if is_train:
        label_encoders = {}
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = 'Unknown'
        if is_train:
            le = LabelEncoder()
            df[col + '_enc'] = le.fit_transform(df[col].fillna('Unknown').astype(str))
            label_encoders[col] = le
        else:
            le = label_encoders[col]
            known = set(le.classes_)
            df[col + '_enc'] = df[col].fillna('Unknown').astype(str).apply(
                lambda x: le.transform([x])[0] if x in known else 0
            )

    # Frequency encoding for high-cardinality IDs
    for col in ['site_id', 'triage_nurse_id']:
        if col not in df.columns:
            df[col] = 'UNKNOWN'
        if is_train:
            freq = df[col].value_counts()
            label_encoders[f'{col}_freq_map'] = freq.to_dict()
            df[col + '_freq'] = df[col].map(freq).fillna(0)
        else:
            freq_map = label_encoders.get(f'{col}_freq_map', {})
            df[col + '_freq'] = df[col].map(freq_map).fillna(0)

    return df, train_medians, label_encoders


# ── Single-patient helper (for app inference) ─────────────────────────────────

def build_patient_df(p: dict) -> pd.DataFrame:
    """
    Build a single-row DataFrame from app form inputs.
    p: dict with keys: age, sex, arrival_mode, insurance_type,
       sbp, dbp, hr, rr, temp, spo2, gcs, pain_score, mental_status,
       chief_complaint, hx_* (bool), bmi (optional)
    """
    sbp  = float(p.get('sbp', 120))
    dbp  = float(p.get('dbp', 74))
    hr   = float(p.get('hr', 80))
    rr   = float(p.get('rr', 16))
    temp = float(p.get('temp', 37.0))
    spo2 = float(p.get('spo2', 98))
    gcs  = int(p.get('gcs', 15))

    map_val   = (sbp + 2 * dbp) / 3
    pp_val    = sbp - dbp
    si_val    = hr / sbp if sbp > 0 else 0
    news2_val = compute_news2(rr, spo2, temp, sbp, hr, gcs)
    age       = int(p.get('age', 50))

    if age < 18:    age_group = 'pediatric'
    elif age < 65:  age_group = 'adult'
    elif age < 80:  age_group = 'older_adult'
    else:           age_group = 'elderly'

    row = {
        'patient_id': 'APP-PATIENT',
        'site_id': 'SITE-APP',
        'triage_nurse_id': 'NURSE-APP',
        'arrival_mode': p.get('arrival_mode', 'walk-in'),
        'arrival_hour': 12,
        'arrival_day': 'Monday',
        'arrival_month': 5,
        'arrival_season': 'spring',
        'shift': 'afternoon',
        'age': age,
        'age_group': age_group,
        'sex': p.get('sex', 'M'),
        'language': p.get('language', 'English'),
        'insurance_type': p.get('insurance_type', 'commercial'),
        'transport_origin': 'community',
        'pain_location': p.get('pain_location', 'unknown'),
        'mental_status_triage': p.get('mental_status', 'alert'),
        'chief_complaint_system': p.get('chief_complaint', ''),
        'num_prior_ed_visits_12m': int(p.get('num_prior_ed_visits_12m', 0)),
        'num_prior_admissions_12m': int(p.get('num_prior_admissions_12m', 0)),
        'num_active_medications': int(p.get('num_active_medications', 0)),
        'num_comorbidities': sum(int(bool(p.get(h, False))) for h in HX_COLS),
        'systolic_bp':          sbp  if not p.get('bp_missing')   else np.nan,
        'diastolic_bp':         dbp  if not p.get('bp_missing')   else np.nan,
        'mean_arterial_pressure': map_val,
        'pulse_pressure':       pp_val,
        'heart_rate':           hr,
        'respiratory_rate':     rr   if not p.get('rr_missing')   else np.nan,
        'temperature_c':        temp if not p.get('temp_missing') else np.nan,
        'spo2':                 spo2 if not p.get('spo2_missing') else np.nan,
        'gcs_total':            gcs,
        'pain_score':           int(p.get('pain_score', 0)),
        'weight_kg':            float(p.get('weight_kg', 75)),
        'height_cm':            float(p.get('height_cm', 170)),
        'bmi':                  float(p.get('bmi', 25.9)),
        'shock_index':          si_val,
        'news2_score':          news2_val,
        'chief_complaint_raw':  p.get('chief_complaint', ''),
    }

    # Add hx_ columns
    for h in HX_COLS:
        row[h] = int(bool(p.get(h, False)))

    return pd.DataFrame([row])


def get_tree_path(tree, patient_row: pd.DataFrame, feature_names: list) -> list:
    """
    Traverse the decision tree for a single patient row.
    Returns list of strings describing the decision path.
    """
    from sklearn.tree import _tree

    tree_ = tree.tree_
    feat_map = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else '?'
        for i in tree_.feature
    ]
    X = patient_row[feature_names].values.flatten()
    path = []
    node = 0

    while tree_.feature[node] != _tree.TREE_UNDEFINED:
        name = feat_map[node]
        threshold = round(float(tree_.threshold[node]), 2)
        value = float(X[feature_names.index(name)])
        if value <= threshold:
            path.append(f"  {name} = {value:.2f} ≤ {threshold} →")
            node = int(tree_.children_left[node])
        else:
            path.append(f"  {name} = {value:.2f} > {threshold} →")
            node = int(tree_.children_right[node])

    leaf_value = tree_.value[node][0]
    leaf_probs = leaf_value / leaf_value.sum()
    pred_class = int(tree.classes_[leaf_probs.argmax()])
    path.append(
        f"  → PREDICT ESI-{pred_class} (confidence {leaf_probs.max():.1%})"
    )
    return path
