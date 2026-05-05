# instruction.md

## Reproducible Implementation Guide – Multi-Task Churn Prediction Framework

---

## 0. Objective

Implement a **multi-task deep learning system** for customer churn prediction with:

* Multi-task learning (3 tasks)
* Risk scoring system
* Rule-based explainability
* Optional XAI comparison (SHAP, LIME)

---

## 1. Environment Setup

### Required libraries

```bash
pip install pandas numpy scikit-learn imbalanced-learn tensorflow shap lime matplotlib
```

---

## 2. Dataset Preparation

### 2.1 Load dataset

* Input: Bank Customer Churn dataset (~10,000 samples)
* Ensure columns:

```
CreditScore, Geography, Gender, Age, Tenure,
Balance, NumOfProducts, HasCrCard,
IsActiveMember, EstimatedSalary, Exited
```

---

### 2.2 Create multi-task labels

```python
# Main task
y_c = df["Exited"]

# Credit score classification
def credit_class(score):
    if score < 580:
        return 0
    elif score <= 700:
        return 1
    else:
        return 2

y_s = df["CreditScore"].apply(credit_class)

# Balance classification
y_b = (df["Balance"] > 100000).astype(int)
```

---

## 3. Data Preprocessing Pipeline

### 3.1 Missing values

* Numerical → median (grouped by Geography + Gender)
* Categorical → mode

---

### 3.2 Outlier handling

* Clip numeric features at:

  * 1st percentile
  * 99th percentile

---

### 3.3 Encoding

* One-hot encode:

  * Geography
  * Gender

---

### 3.4 Normalization

* Apply StandardScaler (z-score)

---

### 3.5 Train/Test split

```python
train_test_split(X, y_c, stratify=y_c, test_size=0.2)
```

---

### 3.6 Handle class imbalance (IMPORTANT)

* Apply **SMOTE ONLY on churn label (y_c)**

```python
from imblearn.over_sampling import SMOTE

X_res, y_c_res = SMOTE().fit_resample(X_train, y_c_train)
```

* Align auxiliary labels:

```python
# Use nearest neighbor mapping
# (Simplest version: reindex based on SMOTE indices or use KNN)
```

---

## 4. Model Architecture

### 4.1 Structure

```
Input → Shared Encoder → 3 Heads
```

---

### 4.2 Build model (TensorFlow/Keras)

```python
from tensorflow.keras import layers, Model, Input

inputs = Input(shape=(input_dim,))

# Shared encoder
x = layers.Dense(128, activation='relu')(inputs)
x = layers.Dropout(0.3)(x)
x = layers.Dense(64, activation='relu')(x)

# Task 1: churn
churn_output = layers.Dense(1, activation='sigmoid', name="churn")(x)

# Task 2: credit score
credit_output = layers.Dense(3, activation='softmax', name="credit")(x)

# Task 3: balance
balance_output = layers.Dense(1, activation='sigmoid', name="balance")(x)

model = Model(inputs, [churn_output, credit_output, balance_output])
```

---

### 4.3 Loss function

```python
loss = {
    "churn": "binary_crossentropy",
    "credit": "categorical_crossentropy",
    "balance": "binary_crossentropy"
}

loss_weights = {
    "churn": 1.0,
    "credit": 0.5,
    "balance": 0.5
}
```

---

### 4.4 Compile

```python
model.compile(
    optimizer="adam",
    loss=loss,
    loss_weights=loss_weights,
    metrics=["accuracy"]
)
```

---

## 5. Training Strategy

### 5.1 Hyperparameters

```
Learning rate: 0.001
Batch size: 32
Epochs: 30–100
Dropout: 0.3
```

---

### 5.2 Validation

* Use 20% of training set as validation

---

### 5.3 Model checkpoint

```python
ModelCheckpoint(
    monitor="val_churn_accuracy",
    save_best_only=True
)
```

---

## 6. Evaluation

### Metrics

* Accuracy
* Precision
* Recall
* F1-score

Use `sklearn.metrics` for computation.

---

## 7. Risk Scoring System

### 7.1 Convert probability to risk

```python
risk_score = churn_pred * 100
```

---

### 7.2 Risk levels

```python
def risk_level(r):
    if r >= 70:
        return "High"
    elif r >= 40:
        return "Medium"
    else:
        return "Low"
```

---

### 7.3 High-risk customers

```python
high_risk = df[risk_score >= 70]
```

Sort descending by risk.

---

## 8. Rule-Based Explanation Module

### Rules

```python
def explain(row, pred_credit):
    reasons = []

    if pred_credit == 0:
        reasons.append("Low credit score")
    if pred_credit == 2:
        reasons.append("High credit score")

    if row["Balance"] < 1000:
        reasons.append("Very low balance")
    if row["Balance"] > 100000:
        reasons.append("High balance")

    if row["Tenure"] <= 2:
        reasons.append("New customer")

    if row["Age"] >= 60:
        reasons.append("Senior")

    return reasons
```

---

### Apply explanation

```python
df["explanation"] = df.apply(...)
```

---

## 9. Optional: XAI Comparison

### 9.1 SHAP

```python
import shap
explainer = shap.KernelExplainer(model.predict, background_data)
```

---

### 9.2 LIME

```python
from lime.lime_tabular import LimeTabularExplainer
```

---

### 9.3 Jaccard similarity

```python
def jaccard(a, b):
    return len(set(a)&set(b)) / len(set(a)|set(b))
```

---

## 10. Final Output

For each customer:

* churn probability
* risk score
* risk level
* explanation

Example:

```json
{
  "customer_id": "C001",
  "risk_score": 92,
  "risk_level": "High",
  "explanation": [
    "Low credit score",
    "High balance",
    "New customer"
  ]
}
```

---

## 11. Pipeline Summary

```
Data → Preprocess → SMOTE → Multi-task Model
→ Predict → Risk Score → Risk Level → Explanation
```

---

## 12. Common Pitfalls

* ❌ Applying SMOTE to all tasks
* ❌ Not aligning auxiliary labels after SMOTE
* ❌ Missing label construction (credit, balance)
* ❌ Using single-task model
* ❌ Ignoring loss weights
* ❌ Confusing SHAP with rule-based explanations

---

## 13. Extensions (Optional)

* Replace MLP with Transformer / TabNet
* Add more auxiliary tasks
* Use learned explanation instead of rules
* Cross-dataset evaluation

---

## END
