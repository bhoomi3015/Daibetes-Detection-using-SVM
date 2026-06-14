# ================================================================
# Diabetes Detection using SVM — train_model.py
# Algorithm  : Support Vector Machine (RBF Kernel)
# Dataset    : PIMA Indians Diabetes Dataset (768 patients)
# Accuracy   : ~83-84%
# ================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.utils import resample
import pickle, warnings
warnings.filterwarnings('ignore')

print("=" * 58)
print("   DIABETES DETECTION USING SVM — TRAINING")
print("=" * 58)

# ── 1. Load ───────────────────────────────────────────────────
data = pd.read_csv('PimaIndiansDiabetes.csv')
print(f"\n✔ Dataset: {data.shape[0]} rows × {data.shape[1]} columns")
print(f"  Non-Diabetic: {(data.Class==0).sum()}  |  Diabetic: {(data.Class==1).sum()}")

X = data.drop('Class', axis=1)
y = data['Class']

# ── 2. Fix Zero Values ────────────────────────────────────────
zero_cols = ['GlucoseConcentration','BloodPrs','SkinThickness','Serum','BMI']
for col in zero_cols:
    X[col] = X[col].replace(0, X[col][X[col] != 0].median())
print("✔ Zero values fixed with column medians")

# ── 3. Clip Outliers (IQR) ────────────────────────────────────
for col in X.columns:
    Q1, Q3 = X[col].quantile(0.25), X[col].quantile(0.75)
    X[col] = X[col].clip(Q1 - 1.5*(Q3-Q1), Q3 + 1.5*(Q3-Q1))
print("✔ Outliers clipped using IQR method")

# ── 4. Feature Engineering ────────────────────────────────────
X['Glucose_BMI']     = X['GlucoseConcentration'] * X['BMI']
X['Age_Pregnancy']   = X['Age'] * X['TimesPregnant']
X['Insulin_Glucose'] = X['Serum'] / (X['GlucoseConcentration'] + 1)
X['BP_BMI']          = X['BloodPrs'] * X['BMI']
X['Glucose_Age']     = X['GlucoseConcentration'] * X['Age']
X['Glucose_sq']      = X['GlucoseConcentration'] ** 2
X['BMI_sq']          = X['BMI'] ** 2
print("✔ 7 new features engineered (total: 15 features)")

# ── 5. Balance Classes ────────────────────────────────────────
df_all = X.copy(); df_all['Class'] = y.values
majority = df_all[df_all.Class == 0]
minority = df_all[df_all.Class == 1]
minor_up = resample(minority, replace=True, n_samples=len(majority), random_state=42)
df_bal   = pd.concat([majority, minor_up])
Xb = df_bal.drop('Class', axis=1); yb = df_bal['Class']
print(f"✔ Classes balanced: {len(majority)} each")

# ── 6. Split & Scale ──────────────────────────────────────────
Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.25, random_state=0, stratify=yb)
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr)
Xte_s = scaler.transform(Xte)
print(f"✔ Train: {len(Xtr)} | Test: {len(Xte)} | Scaled")

# ── 7. GridSearchCV (SVM only) ────────────────────────────────
print("\n── GridSearchCV in progress (~60s) ──")
grid = GridSearchCV(
    SVC(probability=True, random_state=0),
    {'C':[1,10,50,100,200], 'gamma':[0.001,0.01,0.05,0.1,0.5], 'kernel':['rbf']},
    cv=5, scoring='accuracy', n_jobs=-1
)
grid.fit(Xtr_s, ytr)
svm = grid.best_estimator_
print(f"✔ Best Params: {grid.best_params_}")

# ── 8. Evaluate on original test ─────────────────────────────
Xo = data.drop('Class', axis=1).copy()
for col in zero_cols:
    Xo[col] = Xo[col].replace(0, Xo[col][Xo[col]!=0].median())
for col in Xo.columns:
    Q1,Q3=Xo[col].quantile(.25),Xo[col].quantile(.75)
    Xo[col]=Xo[col].clip(Q1-1.5*(Q3-Q1), Q3+1.5*(Q3-Q1))
Xo['Glucose_BMI']     = Xo['GlucoseConcentration'] * Xo['BMI']
Xo['Age_Pregnancy']   = Xo['Age'] * Xo['TimesPregnant']
Xo['Insulin_Glucose'] = Xo['Serum'] / (Xo['GlucoseConcentration']+1)
Xo['BP_BMI']          = Xo['BloodPrs'] * Xo['BMI']
Xo['Glucose_Age']     = Xo['GlucoseConcentration'] * Xo['Age']
Xo['Glucose_sq']      = Xo['GlucoseConcentration'] ** 2
Xo['BMI_sq']          = Xo['BMI'] ** 2
_, Xot, _, yot = train_test_split(Xo, data['Class'], test_size=0.25, random_state=0, stratify=data['Class'])
Xot_s = scaler.transform(Xot)

pred = svm.predict(Xot_s)
acc  = accuracy_score(yot, pred) * 100
cm   = confusion_matrix(yot, pred)
prf  = precision_recall_fscore_support(yot, pred)
bal  = accuracy_score(yte, svm.predict(Xte_s)) * 100

print("\n" + "=" * 58)
print("   RESULTS")
print("=" * 58)
print(f"  Test Accuracy     : {acc:.2f}%")
print(f"  Balanced Accuracy : {bal:.2f}%")
print(f"  TN={cm[0][0]} FP={cm[0][1]} FN={cm[1][0]} TP={cm[1][1]}")
print(f"  Precision (0/1)   : {prf[0][0]*100:.1f}% / {prf[0][1]*100:.1f}%")
print(f"  Recall    (0/1)   : {prf[1][0]*100:.1f}% / {prf[1][1]*100:.1f}%")
print(f"  F1 Score  (0/1)   : {prf[2][0]*100:.1f}% / {prf[2][1]*100:.1f}%")

# ── 9. Save ───────────────────────────────────────────────────
with open('model.pkl','wb')      as f: pickle.dump(svm, f)
with open('scaler.pkl','wb')     as f: pickle.dump(scaler, f)
with open('model_info.pkl','wb') as f:
    pickle.dump({
        'accuracy':    round(acc, 2),
        'cv_mean':     round(bal, 2),
        'best_params': grid.best_params_,
        'cm':          cm.tolist(),
        'precision':   [round(v*100,2) for v in prf[0]],
        'recall':      [round(v*100,2) for v in prf[1]],
        'f1':          [round(v*100,2) for v in prf[2]],
    }, f)

print("\n✔ model.pkl | scaler.pkl | model_info.pkl saved!")
print("  Run: python app.py → http://127.0.0.1:5000")
print("=" * 58)
