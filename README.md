# Hotel Booking Cancellation Prediction

<p align="center">
  <strong>Exploratory Data Analysis · Data Preprocessing · Feature Engineering · Machine Learning</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter" />
  <img src="https://img.shields.io/badge/Project-Classification-2ea44f" />
</p>

## Overview

A machine learning project exploring the factors associated with hotel booking cancellations through systematic data preprocessing, feature extraction, feature construction, and feature selection.

The project investigates how different preprocessing strategies, distance metrics, and feature representations influence classification workflows. It also examines the importance of selecting informative features while avoiding data leakage during model development.

## Project Workflow

```mermaid
flowchart TD
    A["Hotel Booking Dataset"] --> B["Data Inspection & Cleaning"]
    B --> C["Baseline Classification"]
    C --> D["Curse of Dimensionality"]
    D --> E["Numeric Preprocessing"]
    E --> F["Scaling & Distance Metrics"]
    F --> G["Machine Learning Pipeline"]
    G --> H["Feature Extraction"]
    H --> I["Feature Construction"]
    I --> J["Feature Importance"]
    J --> K["Feature Selection"]
    K --> L["Model Evaluation"]
```

## Dataset

The project uses the Hotel Booking Demand dataset.

| Attribute | Details |
|---|---|
| Original observations | 119,390 |
| Observations retained for supervised modelling | 119,380 |
| Prediction target | `is_canceled` |
| Problem type | Binary classification |
| Target classes | Not canceled / Canceled |

The target variable indicates whether a hotel booking was canceled.

## Technical Workflow

### 1. Baseline Classification

A Logistic Regression classifier establishes a baseline for cancellation prediction. Numeric and categorical features are processed through a Scikit-learn preprocessing pipeline.

### 2. Curse of Dimensionality

A synthetic experiment investigates how pairwise Euclidean-distance distributions change as the number of features increases.

### 3. Numeric Data Preprocessing

The workflow explores:

- Quantile and equal-width binning
- Feature binarisation
- Distribution analysis
- Min-Max scaling
- Standard scaling
- Robust scaling
- Outlier and invalid-value handling

### 4. Distance Metrics and Classification

K-Nearest Neighbours experiments compare Euclidean and Manhattan distance metrics under different scaling strategies.

### 5. Feature Extraction

Additional features are derived from booking dates and customer behaviour, including arrival-related temporal features, lead-time categories, and total guest counts.

Categorical encoding and TF-IDF vectorisation are also explored.

### 6. Feature Construction

The project develops additional representations through:

- Ratio features
- Interaction features
- Group-level aggregate features
- Polynomial features

Learned preprocessing operations are fitted on training data to reduce data leakage.

### 7. Feature Importance and Selection

Multiple approaches are explored to identify informative features:

- Random Forest feature importance
- Mutual information
- Permutation importance
- Correlation filtering
- Chi-square feature selection

## Selected Results

| Experiment | Metric | Result |
|---|---|---:|
| Logistic Regression baseline | Accuracy | 81.69% |
| Logistic Regression baseline | F1-score | 72.45% |
| Logistic Regression baseline | ROC-AUC | 89.75% |
| RobustScaler + Euclidean KNN | Accuracy | 78.05% |
| RobustScaler + Euclidean KNN | F1-score | 68.19% |
| Numeric preprocessing pipeline | Mean CV accuracy | 77.31% |
| Selected-feature KNN | Accuracy | 80.80% |
| Selected-feature KNN | F1-score | 73.50% |

**Note:** These results come from separate experiments with different feature representations and evaluation designs. They should not be interpreted as a controlled, sequential comparison of model improvements.

## Visual Results

Add the generated charts to the `assets/` directory and display them here.

### Distance distribution

`assets/distance-ratio.png`

### KNN scaling and distance comparison

`assets/knn-comparison.png`

### Feature selection

`assets/feature-reduction.png`

## Repository Structure

```text
hotel-booking-cancellation-prediction/
│
├── README.md
├── hotel-booking-cancellation-prediction.ipynb
├── hotel-booking-cancellation-prediction-report.pdf
├── requirements.txt
├── .gitignore
│
└── assets/
    ├── distance-ratio.png
    ├── knn-comparison.png
    └── feature-reduction.png
```

## Tools and Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook

## Reproducibility

1. Clone this repository.
2. Install the dependencies listed in `requirements.txt`.
3. Open the Jupyter Notebook.
4. Run the notebook sequentially from beginning to end.

The notebook retrieves the dataset from its public source, so an internet connection is required.

## Key Takeaways

This project demonstrates the importance of preprocessing, feature representation, scaling, and feature selection in machine learning workflows.

It also highlights why leakage prevention and appropriate evaluation design are essential when comparing different modelling experiments.

---

**Author:** Prantika Biswas
