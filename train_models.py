"""
Sentinel — Model Training Script
Run once locally to generate artifacts/ directory for the Shiny app.

Usage:
    python train_models.py

Reads data from: ../triagegeist/ (relative to this file)
Saves artifacts to: ./artifacts/
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, _tree
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

# ── Add feature_engineering to path ──────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from feature_engineering import (
    engineer_features, TREE_FEATURES, LGBM_FEATURES, HX_COLS
)

SEED = 42
ARTIFACTS_DIR = os.path.join(HERE, 'artifacts')
DATA_DIR = os.path.join(HERE, '..', 'triagegeist')

os.makedirs(ARTIFACTS_DIR, exist_ok=True)
print(f"Artifacts will be saved to: {ARTIFACTS_DIR}")
print(f"Reading data from:          {DATA_DIR}\n")


# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
train = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
test  = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
cc    = pd.read_csv(os.path.join(DATA_DIR, 'chief_complaints.csv'))
ph    = pd.read_csv(os.path.join(DATA_DIR, 'patient_history.csv'))

train = train.merge(cc[['patient_id', 'chief_complaint_raw']], on='patient_id', how='left')
train = train.merge(ph, on='patient_id', how='left')
test  = test.merge(cc[['patient_id', 'chief_complaint_raw']], on='patient_id', how='left')
test  = test.merge(ph, on='patient_id', how='left')

print(f"Train: {train.shape}  |  Test: {test.shape}")


# ── Feature engineering ───────────────────────────────────────────────────────
print("\nEngineering features...")
train_eng, TRAIN_MEDIANS, LABEL_ENCODERS = engineer_features(train, is_train=True)
test_eng, _, _ = engineer_features(
    test, train_medians=TRAIN_MEDIANS, label_encoders=LABEL_ENCODERS, is_train=False
)

X_train = train_eng[LGBM_FEATURES].fillna(0)
y_train = train_eng['triage_acuity']
X_test  = test_eng[LGBM_FEATURES].fillna(0)
X_tree  = train_eng[TREE_FEATURES].fillna(0)

print(f"LGBM features: {len(LGBM_FEATURES)}  |  Tree features: {len(TREE_FEATURES)}")


# ── Balanced sample weights ───────────────────────────────────────────────────
class_counts = y_train.value_counts()
class_weights = {c: len(y_train) / (5 * class_counts[c]) for c in range(1, 6)}
sample_weights = np.array([class_weights[y] for y in y_train])


# ── Decision trees ────────────────────────────────────────────────────────────
print("\nTraining decision trees...")

# Shallow tree (depth=3) — bedside card / visualization
shallow_tree = DecisionTreeClassifier(
    max_depth=3, min_samples_leaf=200, class_weight='balanced', random_state=SEED
)
shallow_tree.fit(X_tree, y_train)
shallow_kappa = cohen_kappa_score(y_train, shallow_tree.predict(X_tree), weights='linear')
print(f"  Shallow tree (depth=3) train kappa: {shallow_kappa:.4f}")

# Deep tree (depth=10) — rule extraction
deep_tree = DecisionTreeClassifier(
    max_depth=10, min_samples_leaf=25, class_weight='balanced', random_state=SEED
)
deep_tree.fit(X_tree, y_train)
deep_kappa = cohen_kappa_score(y_train, deep_tree.predict(X_tree), weights='linear')
print(f"  Deep tree (depth=10) train kappa:   {deep_kappa:.4f}")

# Depth sweep for the "tree depth vs kappa" chart
print("\n  Depth sweep...")
depth_kappas = []
for d in range(1, 15):
    t = DecisionTreeClassifier(
        max_depth=d, min_samples_leaf=25, class_weight='balanced', random_state=SEED
    )
    t.fit(X_tree, y_train)
    k = cohen_kappa_score(y_train, t.predict(X_tree), weights='linear')
    depth_kappas.append((d, k))
    print(f"    depth={d:2d} → kappa={k:.4f}")

# Save depth-kappa chart
fig, ax = plt.subplots(figsize=(8, 4), facecolor='#1a1f2e')
ax.set_facecolor('#1a1f2e')
depths, kappas = zip(*depth_kappas)
ax.plot(depths, kappas, 'o-', color='#4CAF50', linewidth=2, markersize=6)
ax.axhline(0.87, color='#ff8c00', linestyle='--', alpha=0.7, label='LightGBM OOF baseline')
ax.set_xlabel('Tree Depth', color='#e2e8f0')
ax.set_ylabel('Linear Weighted Kappa', color='#e2e8f0')
ax.set_title('Decision Tree Depth vs. Predictive Accuracy', color='#e2e8f0', fontsize=13)
ax.tick_params(colors='#e2e8f0')
ax.legend(facecolor='#1a1f2e', labelcolor='#e2e8f0')
for spine in ax.spines.values():
    spine.set_edgecolor('#3a3f52')
plt.tight_layout()
chart_path = os.path.join(ARTIFACTS_DIR, 'tree_depth_vs_kappa.png')
plt.savefig(chart_path, dpi=120, bbox_inches='tight')
plt.close()
print(f"  Saved: {chart_path}")


# ── Rule extraction ───────────────────────────────────────────────────────────
print("\nExtracting decision tree rules...")

def extract_rules(tree_model, feature_names, response_var='triage_acuity'):
    tree_ = tree_model.tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else 'undefined'
        for i in tree_.feature
    ]
    class_mapping = {int(cls): f'ESI-{cls}' for cls in tree_model.classes_}

    def recurse(node, depth):
        indent = '  ' * depth
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = round(tree_.threshold[node], 3)
            yield f'{indent}{name} is ≤ {threshold}'
            yield from recurse(tree_.children_left[node], depth + 1)
            yield f'{indent}{name} is > {threshold}'
            yield from recurse(tree_.children_right[node], depth + 1)
        else:
            value = tree_.value[node][0]
            probs = value / value.sum()
            prob_dict = {
                class_mapping[int(cls)]: round(float(p), 3)
                for cls, p in zip(tree_model.classes_, probs)
            }
            dominant = max(prob_dict, key=prob_dict.get)
            yield f'{indent}PREDICT {dominant} | probs: {prob_dict}'

    return list(recurse(0, 0))

rules = extract_rules(deep_tree, feature_names=TREE_FEATURES)
rules_text = '\n'.join(rules)

rules_path = os.path.join(ARTIFACTS_DIR, 'triage_rules.txt')
with open(rules_path, 'w') as f:
    f.write(rules_text)

n_chars = len(rules_text)
est_tokens = n_chars // 4
print(f"  {len(rules):,} rules  |  ~{est_tokens:,} tokens  |  saved: {rules_path}")

# Truncate to depth ≤ 6 for LLM context
MAX_LLM_TOKENS = 50_000
if est_tokens > MAX_LLM_TOKENS:
    truncated = [r for r in rules if (len(r) - len(r.lstrip())) // 2 <= 6]
    rules_for_llm = '\n'.join(truncated)
    print(f"  Truncated to depth ≤ 6: {len(truncated):,} rules, ~{len(rules_for_llm)//4:,} tokens")
else:
    rules_for_llm = rules_text

llm_rules_path = os.path.join(ARTIFACTS_DIR, 'triage_rules_for_llm.txt')
with open(llm_rules_path, 'w') as f:
    f.write(rules_for_llm)


# ── LightGBM 5-fold CV ────────────────────────────────────────────────────────
print("\nTraining LightGBM (5-fold CV)...")

LGBM_PARAMS = {
    'objective': 'multiclass',
    'num_class': 5,
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'max_depth': 7,
    'num_leaves': 63,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_samples': 30,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': SEED,
    'verbose': -1,
    'n_jobs': -1,
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
y_train_0 = y_train - 1  # 0-indexed

oof_probs   = np.zeros((len(X_train), 5))
test_probs  = np.zeros((len(X_test), 5))
fold_kappas = []
lgbm_models = []

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train_0.iloc[tr_idx], y_train_0.iloc[val_idx]
    sw_tr = sample_weights[tr_idx]

    model = lgb.LGBMClassifier(**LGBM_PARAMS)
    model.fit(
        X_tr, y_tr,
        sample_weight=sw_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )

    val_probs = model.predict_proba(X_val)
    oof_probs[val_idx] = val_probs
    test_probs += model.predict_proba(X_test) / 5

    val_preds = val_probs.argmax(axis=1) + 1
    fold_kappa = cohen_kappa_score(y_val + 1, val_preds, weights='linear')
    fold_kappas.append(fold_kappa)
    lgbm_models.append(model)
    print(f"  Fold {fold+1}: kappa = {fold_kappa:.4f}  |  iter = {model.best_iteration_}")

oof_preds = oof_probs.argmax(axis=1) + 1
oof_kappa = cohen_kappa_score(y_train, oof_preds, weights='linear')
print(f"\n  OOF Linear Weighted Kappa: {oof_kappa:.4f}")
print(f"  Fold kappas: {[round(k, 4) for k in fold_kappas]}")

# Feature importance chart
fi_df = pd.DataFrame({
    'feature': LGBM_FEATURES,
    'importance': lgbm_models[0].feature_importances_,
}).sort_values('importance', ascending=True).tail(20)

fig, ax = plt.subplots(figsize=(8, 7), facecolor='#1a1f2e')
ax.set_facecolor('#1a1f2e')
ax.barh(fi_df['feature'], fi_df['importance'], color='#4CAF50', alpha=0.85)
ax.set_xlabel('Feature Importance (Gain)', color='#e2e8f0')
ax.set_title('Top 20 Features — LightGBM', color='#e2e8f0', fontsize=13)
ax.tick_params(colors='#e2e8f0', labelsize=8)
for spine in ax.spines.values():
    spine.set_edgecolor('#3a3f52')
plt.tight_layout()
fi_path = os.path.join(ARTIFACTS_DIR, 'feature_importance.png')
plt.savefig(fi_path, dpi=120, bbox_inches='tight')
plt.close()
print(f"  Saved: {fi_path}")


# ── Save all artifacts ────────────────────────────────────────────────────────
print("\nSaving artifacts...")

joblib.dump(lgbm_models,    os.path.join(ARTIFACTS_DIR, 'lgbm_models.pkl'))
joblib.dump(deep_tree,      os.path.join(ARTIFACTS_DIR, 'deep_tree.pkl'))
joblib.dump(shallow_tree,   os.path.join(ARTIFACTS_DIR, 'shallow_tree.pkl'))
joblib.dump(TRAIN_MEDIANS,  os.path.join(ARTIFACTS_DIR, 'train_medians.pkl'))
joblib.dump(LABEL_ENCODERS, os.path.join(ARTIFACTS_DIR, 'label_encoders.pkl'))
joblib.dump({
    'TREE_FEATURES': TREE_FEATURES,
    'LGBM_FEATURES': LGBM_FEATURES,
    'HX_COLS':       HX_COLS,
    'oof_kappa':     oof_kappa,
    'fold_kappas':   fold_kappas,
    'depth_kappas':  depth_kappas,
}, os.path.join(ARTIFACTS_DIR, 'metadata.pkl'))

# Save test predictions
test_preds = test_probs.argmax(axis=1) + 1
sub = pd.DataFrame({'patient_id': test['patient_id'], 'triage_acuity': test_preds})
sub_path = os.path.join(
    HERE, '..', 'triagegeist',
    f'submission_sentinel_kappa_{oof_kappa:.4f}'.replace('.', 'p') + '.csv'
)
sub.to_csv(sub_path, index=False)
print(f"  Submission saved: {sub_path}")

print("\n✓ All artifacts saved to:", ARTIFACTS_DIR)
print("\nArtifacts directory contents:")
for f in sorted(os.listdir(ARTIFACTS_DIR)):
    size = os.path.getsize(os.path.join(ARTIFACTS_DIR, f))
    print(f"  {f:<40} {size/1024:>8.1f} KB")

print(f"\nReady to run app: python app.py")
print(f"OOF Kappa: {oof_kappa:.4f}")
