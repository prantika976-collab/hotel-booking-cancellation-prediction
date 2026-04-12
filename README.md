# 🏨 Hotel Booking Cancellation Prediction

### 📊 Feature Engineering Capstone Project

---

## 📌 Project Overview

In the modern hospitality industry, **booking cancellations** lead to significant revenue loss, inefficient resource allocation, and poor demand planning.

This project focuses on building a **machine learning system** to predict whether a hotel booking will be canceled or not.

👉 The key objective is **NOT just model building**, but to demonstrate how:

* Feature Engineering
* Data Preprocessing
* Feature Selection

👉 directly impact **model performance, stability, and interpretability**.

---

## 🎯 Business Objective

Predict **booking cancellation risk (`is_canceled`)** so that hotels can:

* 💰 Reduce revenue loss
* 📅 Optimize room allocation
* 🎯 Target high-risk customers
* 🧾 Apply smarter cancellation policies

---

## 🗂️ Dataset

* 📌 Hotel Booking Dataset
* Contains booking information such as:

  * Lead time
  * Average Daily Rate (ADR)
  * Number of guests
  * Stay duration
  * Special requests

---

## ⚙️ Tech Stack

* 🐍 Python
* 📊 pandas, numpy
* 📈 matplotlib, seaborn
* 🤖 scikit-learn

---

## 🔬 Project Workflow

### 🔹 1. Baseline Model

* Minimal preprocessing
* Logistic Regression / KNN
* **F1 Score: ~0.68**

👉 Established a starting benchmark

---

### 🔹 2. Curse of Dimensionality

* Demonstrated effect of increasing features
* Showed how distance loses meaning in high dimensions

👉 Justified need for feature selection

---

### 🔹 3. Numeric Preprocessing

Applied:

* Binning (lead_time, adr)
* Binarization (high ADR customers)
* Scaling techniques:

  * MinMaxScaler
  * StandardScaler
  * **RobustScaler (Best)**

📈 **F1 Improved: 0.68 → 0.78**

---

### 🔹 4. Distance Metrics & Scaling

* Compared:

  * Euclidean vs Manhattan distance
* Evaluated:

  * No scaling vs StandardScaler vs RobustScaler

👉 **Best Performance: RobustScaler + Manhattan Distance**

---

### 🔹 5. End-to-End Pipeline

Built a modular pipeline using:

* ColumnTransformer
* Log transformation
* Power transformation
* Scaling + Model

📊 Cross-validation ensured **robust performance (~0.63 F1)**

---

### 🔹 6. Feature Extraction

Created meaningful features:

* 📅 Date-based:

  * Month, Weekday, Quarter
* 📊 Behavioral:

  * Lead time buckets
  * Stay duration
* 📝 Text:

  * TF-IDF on room type

👉 Improved data representation significantly

---

### 🔹 7. Feature Construction

Engineered advanced features:

* 📊 Ratio features
* 🔗 Interaction features
* 🏨 Aggregated features
* 📈 Polynomial features

👉 Captured hidden relationships in data

---

### 🔹 8. Feature Importance & Selection

Used multiple methods:

* 🌳 Random Forest Importance
* 🔗 Mutual Information
* 🔄 Permutation Importance

Feature Selection applied:

* Correlation filtering
* Chi-square
* Mutual Information ranking

📉 Reduced features: **265 → 20**

📊 Final F1 Score: **~0.68**

---

## 📊 Final Results

| Stage                     | Features  | Model | F1 Score |
| ------------------------- | --------- | ----- | -------- |
| Baseline                  | Low       | KNN   | 0.68     |
| After Preprocessing       | Medium    | KNN   | 0.78     |
| After Feature Engineering | High      | KNN   | 0.78     |
| After Feature Selection   | Optimized | KNN   | 0.68     |

---

## 💡 Key Insights

* ✅ **Feature Scaling had the biggest impact**
* ⚠️ More features ≠ Better performance
* 🎯 Feature selection improves interpretability
* 📉 High dimensionality can hurt model performance

---

## 🧠 Business Insights

* 📅 Long lead-time bookings → higher cancellation risk
* 💰 Price per person → reflects customer sensitivity
* 👨‍👩‍👧 Group bookings → lower cancellation probability
* 📊 Special requests → higher engagement

---

## 🚀 Business Recommendations

* ✔️ Apply stricter cancellation rules for early bookings
* ✔️ Offer discounts to high-risk customers
* ✔️ Prioritize high-value bookings
* ✔️ Use predictive alerts for proactive decision-making

---

## 📁 Project Structure

```
FeatureEngineering_Capstone.ipynb   # Main notebook  
Report.pdf                         # Detailed report  
requirements.txt                   # Dependencies  
```

---

## ▶️ How to Run

1. Clone the repository
2. Install dependencies:

```
pip install -r requirements.txt
```

3. Open the notebook and run all cells

---

## 📌 Key Takeaway

> **Well-engineered features outperform complex models.**

---

## 👩‍💻 Author

**Prantika Biswas**
BS in Data Science & AI

---

## ⭐ If you found this useful, consider giving it a star!
