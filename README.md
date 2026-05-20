# 🧠 PersonaSense v1

## Big Five Personality Prediction using NLP & Machine Learning

---

# 📌 1. Overview

PersonaSense v1 is an end-to-end **Natural Language Processing (NLP)** system designed to predict the **Big Five personality traits** from textual data.

The system models:

* **What is written** → lexical content (TF-IDF)
* **How it is written** → linguistic (stylometric) behavior

This project focuses on:

* Interpretability
* Experimental rigor
* Real-world applicability

---

# 🎯 2. Objective

> To automatically predict personality traits from text using structured feature engineering and machine learning models.

---

# 🧠 3. Problem Formulation

* **Input:** Essay text
* **Output:** 5 personality traits
* **Type:** Multi-label classification

---

# 📊 4. Dataset

* ~2,468 essays
* Binary labels (0/1)

| Trait | Description       |
| ----- | ----------------- |
| EXT   | Extraversion      |
| NEU   | Neuroticism       |
| AGR   | Agreeableness     |
| CON   | Conscientiousness |
| OPN   | Openness          |

---

# ⚙️ 5. System Pipeline

```text
Raw Text → Preprocessing → Feature Extraction → Feature Fusion → Scaling → Model → Evaluation → Prediction
```

---

# 🔧 6. Preprocessing

## ✅ Steps Performed

* Lowercasing
* Cleaning text
* Tokenization
* Label encoding

## ❌ Not Used

* Stopword removal
* Lemmatization / stemming

### 🧠 Why?

Function words (e.g., “I”, “we”, “my”) carry important personality signals, so removing them would reduce model effectiveness.

---

# 🧠 7. Feature Engineering

---

## 🔹 7.1 TF-IDF Features

* Unigrams + Bigrams

### Why?

Captures important word frequency patterns related to personality.

---

## 🔹 7.2 Linguistic (Stylometric) Features

* Word count
* Sentence length
* Lexical diversity

### Why?

Captures writing behavior and cognitive style, which are strong indicators of personality traits.

---

## 🔹 7.3 POS Features

### Why?

To capture syntactic structure and grammatical patterns.

---

## 🔹 7.4 LIWC Features (Experimental)

### Why?

To incorporate psychological categories (emotion, cognition).

### Result:

❌ Did not improve performance

---

## 🔹 7.5 GloVe Embeddings (Experimental)

### Why?

To capture semantic meaning of words

### Result:

❌ Reduced performance

---

## 🔹 7.6 Feature Scaling

### Why?

To normalize feature values and improve model convergence

### Result:

✅ Improved performance

---

# 🤖 8. Model Selection and Justification

---

## 🔹 Logistic Regression

### Why used?

* Works well with **high-dimensional sparse data (TF-IDF)**
* Fast and efficient
* Produces stable results

### Result:

✔ Best performing model

---

## 🔹 Support Vector Machine (LinearSVC)

### Why used?

* Common NLP benchmark
* Effective in high-dimensional space

### Result:

❌ Unstable predictions

---

## 🔹 Random Forest

### Why used?

* Captures non-linear patterns
* Robust to noise

### Result:

⚠️ Moderate performance

---

## 🏆 Final Model Selection

```text
Logistic Regression + TF-IDF + Linguistic (Stylometric) + Scaling
```

---

# 🧪 9. Experimental Setup

---

## Principle

```text
One experiment = one controlled change
```

---

# 📊 10. MASTER EXPERIMENT TABLE (FINAL)

| Exp | Model               | Features                       | EXT    | NEU    | AGR    | CON    | OPN    | Micro F1   | Remarks            |
| --- | ------------------- | ------------------------------ | ------ | ------ | ------ | ------ | ------ | ---------- | 
| E1  | Logistic Regression | TF-IDF + Linguistic            | 0.6211 | 0.5714 | 0.6055 | 0.5996 | 0.6139 | **0.6029** |Best  baseline      |
| E2  | Logistic Regression | TF-IDF + Linguistic            | 0.6042 | 0.5726 | 0.5631 | 0.5996 | 0.6104 | 0.5903     | Variation          |
| E3  | Logistic Regression | TF-IDF + Linguistic            | 0.6168 | 0.5738 | 0.5891 | 0.6133 | 0.6023 | 0.5994     | Stable             |
| E4  | Logistic Regression | TF-IDF + Linguistic + POS      | 0.6185 | 0.5772 | 0.5805 | 0.5972 | 0.6212 | 0.5990     | Slight improvement |
| E5  | Logistic Regression | TF-IDF + Linguistic + POS      | 0.6168 | 0.5738 | 0.5891 | 0.6133 | 0.6023 | 0.5994     | Consistent         |
| E6  | Logistic Regression | TF-IDF + Linguistic + Scaling  | 0.6191 | 0.6067 | 0.5964 | 0.5992 | 0.6214 | **0.6085** | 🚀 Best overall    |
| E7  | Logistic Regression | TF-IDF + Linguistic (Balanced) | 0.6042 | 0.5726 | 0.5631 | 0.5996 | 0.6104 | 0.5903     | No improvement     |
| E8  | Logistic Regression | TF-IDF + Linguistic (C=2.0)    | 0.6168 | 0.5738 | 0.5891 | 0.6133 | 0.6023 | 0.5994     | No major gain      |
| E9  | Random Forest       | TF-IDF + Linguistic            | 0.5650 | 0.5792 | 0.6120 | 0.5619 | 0.6168 | 0.5879     | Moderate           |
| E10 | SVM                 | TF-IDF + Linguistic            | 0.7077 | 0.6418 | 0.6931 | 0.0074 | 0.0148 | 0.4393     | ❌ Unstable         |

---

# 📊 11. Model Comparison 

| Model               | Micro F1   |
| ------------------- | ---------- |
| Logistic Regression | **0.5984** |
| Random Forest       | 0.5879     |
| SVM                 | 0.4393     |

---

# 🧠 12. Key Observations

---

## 🔹 Feature Insights

* TF-IDF + linguistic features perform best
* POS gives slight improvement
* LIWC & GloVe are ineffective

---

## 🔹 Model Insights

* Logistic Regression performs best
* Random Forest is moderate
* SVM is unstable

---

## 🔹 Trait Insights

* OPN and EXT are easier to predict
* AGR is hardest

---

# 🌐 13. System Implementation

* Web-based interface
* Real-time predictions
* Visualization (charts)

---

# 🔬 14. Why Not Deep Learning?

* Small dataset (~2.4k samples)
* High risk of overfitting
* Computational cost

👉 Classical ML performed better

---

# 🧠 15. Conclusion

PersonaSense demonstrates that:

> Carefully engineered linguistic features combined with classical machine learning can effectively predict personality traits from text in low-resource environments.

---

## Project Screenshots

### Home Page
![Home Page](assets/streamlit[home].png)

### Prediction Result
![Prediction](assets/example-1.png)

### Prediction Result
![Architecture](assets/example-2.png)