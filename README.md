#      Hotel Booking Cancellation Prediction

<p align="center">
  <strong>Exploring Data Preprocessing, Feature Engineering & Machine Learning</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/Project-Binary%20Classification-2EA44F" />
</p>

---

## Overview

Hotel booking cancellations can affect revenue planning, room allocation, and operational efficiency. Understanding the characteristics associated with cancellations can help identify patterns in booking behaviour and support better decision-making.

This project explores **hotel booking cancellation prediction** through a structured machine learning workflow, with particular emphasis on data preprocessing, feature extraction, feature construction, and feature selection.

Rather than focusing exclusively on model performance, the analysis investigates how different preprocessing strategies, feature representations, scaling methods, and distance metrics influence machine learning workflows.

The project also examines the curse of dimensionality and explores multiple techniques for identifying informative features.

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

    style A fill:#dbeafe,stroke:#2563eb,color:#172554
    style L fill:#dcfce7,stroke:#16a34a,color:#14532d
```

## Dataset

The analysis uses the **Hotel Booking Demand dataset**, containing booking information from two hotel types:

- City hotels
- Resort hotels

The prediction target is `is_canceled`, which indicates whether a booking was canceled.

| Dataset characteristic | Value |
|---|---:|
| Original observations | 119,390 |
| Observations retained for supervised modelling | 119,380 |
| Original columns | 36 |
| Prediction target | `is_canceled` |
| Problem type | Binary classification |

Ten observations with missing or invalid target values are excluded from supervised modelling.

The dataset contains information relating to booking lead time, arrival dates, length of stay, customer composition, pricing, distribution channels, special requests, and other booking attributes.

## Technical Approach

### 1. Baseline Classification

A Logistic Regression classifier establishes a baseline for predicting booking cancellations.

The preprocessing workflow includes:

- Median imputation for numerical variables.
- Most-frequent-value imputation for categorical variables.
- Standard scaling of numerical features.
- One-hot encoding of categorical features.
- Stratified train-test splitting.

Preprocessing transformations are fitted on the training data to reduce data leakage.

### 2. Curse of Dimensionality

A synthetic classification experiment investigates how increasing the number of dimensions affects pairwise Euclidean distances.

The experiment considers datasets with 2, 10, 50, and 200 features.

The minimum-to-maximum distance ratio increases as dimensionality grows, illustrating how the relative contrast between pairwise distances can diminish in higher-dimensional spaces.

#### Pairwise Distance Distributions

![Pairwise distance distributions across dimensions](assets/pairwise-distance-distributions.webp)

#### Minimum-to-Maximum Distance Ratio

![Minimum-to-maximum distance ratio](assets/distance-ratio-by-dimensions.webp)

### 3. Numeric Data Preprocessing

Six numerical variables are examined:

- Lead time
- Average Daily Rate (ADR)
- Total special requests
- Weeknight stays
- Weekend-night stays
- Number of adults

The preprocessing experiments include:

| Technique | Purpose |
|---|---|
| Quantile binning | Divide continuous values into quantile-based intervals |
| Equal-width binning | Create intervals of equal numerical width |
| Binarisation | Convert a numerical variable into binary categories |
| Min-Max scaling | Transform values into a bounded range |
| Standard scaling | Standardise features using mean and standard deviation |
| Robust scaling | Scale features using median and interquartile range |

Invalid negative values in relevant numerical variables are treated as missing before modelling, with imputation performed within the training workflow.

#### ADR Scaling Distributions

The following visualisation compares the original ADR distribution with its Min-Max, Standard, and Robust scaled representations.

![ADR scaling distributions](assets/adr-scaling-distributions.webp)

### 4. Distance Metrics and KNN Classification

K-Nearest Neighbours (KNN) experiments investigate the influence of feature scaling and distance metrics on classification performance.

The following configurations are compared:

- No scaling
- StandardScaler
- RobustScaler

Each configuration is evaluated using:

- Euclidean distance
- Manhattan distance

#### KNN Performance Comparison

![KNN performance by scaling method and distance metric](assets/knn-scaling-distance-comparison.webp)

Robust scaling performs favourably in this experiment. RobustScaler combined with Manhattan distance achieves the highest accuracy, while RobustScaler combined with Euclidean distance achieves the highest F1-score.

### 5. Machine Learning Pipeline

A numerical preprocessing pipeline is implemented using Scikit-learn.

The workflow combines:

1. Missing-value imputation.
2. Numerical transformations.
3. Feature scaling.
4. KNN classification.
5. Stratified five-fold cross-validation.

The pipeline demonstrates how preprocessing and model estimation can be integrated into a reproducible workflow.

### 6. Feature Extraction

Additional features are derived from existing booking attributes to capture temporal and behavioural information.

Examples include:

- Arrival weekday
- Weekend indicator
- Arrival month and quarter
- Lead-time categories
- Booking-to-arrival duration
- Long-stay indicator
- Total guest count

Categorical encoding and TF-IDF vectorisation are also explored to demonstrate alternative feature representation techniques.

The resulting encoded and TF-IDF representation contains **268 features**.

### 7. Feature Construction

Feature construction expands the original representation through additional numerical and interaction-based features.

The experiments include:

- Ratio features, such as price per person and requests per night.
- Family-related indicators.
- Interaction features.
- Hotel-level aggregate features.
- Polynomial features.

Learned transformations and aggregate statistics are fitted using training data to reduce leakage from held-out observations.

### 8. Feature Importance and Selection

Multiple feature-ranking and selection techniques are explored to identify informative variables.

| Technique | Purpose |
|---|---|
| Random Forest importance | Estimate feature importance using tree-based impurity reduction |
| Mutual information | Measure statistical dependence between features and the target |
| Permutation importance | Evaluate performance changes after shuffling individual features |
| Correlation filtering | Identify and remove highly correlated features |
| Chi-square selection | Evaluate associations between non-negative features and the target |

The analysis also compares the overlap between feature rankings to understand where different selection methods agree or disagree.

#### Random Forest — Top 12 Feature Importances

![Random Forest top 12 feature importances](assets/random-forest-feature-importance.webp)

The analysis repeatedly identifies booking lead time, booking-to-arrival duration, ADR, special requests, and selected categorical booking attributes as informative signals.

The final selection workflow reduces the 268-feature representation to **20 selected features**.

## Results

The following table summarises selected results from the experiments.

| Experiment | Evaluation metric | Result |
|---|---|---:|
| Logistic Regression baseline | Accuracy | 81.69% |
| Logistic Regression baseline | F1-score | 72.45% |
| Logistic Regression baseline | ROC-AUC | 89.75% |
| RobustScaler + Euclidean KNN | Accuracy | 78.05% |
| RobustScaler + Euclidean KNN | F1-score | 68.19% |
| Numeric preprocessing pipeline | Mean cross-validation accuracy | 77.31% |
| Selected-feature KNN | Accuracy | 80.80% |
| Selected-feature KNN | F1-score | 73.50% |

#### Baseline Model Evaluation

The Logistic Regression baseline is further examined using a confusion matrix to understand its classification outcomes.

![Baseline Logistic Regression confusion matrix](assets/baseline-confusion-matrix.webp)

### Interpreting the Results

The baseline Logistic Regression achieves an ROC-AUC of 0.8975, indicating good discrimination between canceled and non-canceled bookings.

Robust scaling improves the six-feature KNN experiment relative to the unscaled configurations.

The selected-feature KNN experiment achieves an F1-score of 0.7350 using a reduced feature representation.

**Important:** These results come from separate experiments with different feature representations and evaluation procedures. They should not be interpreted as a controlled, sequential comparison of model improvements. In particular, the feature-selection experiment uses the feature-extraction representation; the separately constructed Task 7 features are not included in that reported selected-feature result.

## Tools & Technologies

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data manipulation | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Development environment | Jupyter Notebook |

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
    ├── knn-scaling-distance-comparison.webp
    ├── distance-ratio-by-dimensions.webp
    ├── pairwise-distance-distributions.webp
    ├── random-forest-feature-importance.webp
    ├── adr-scaling-distributions.webp
    └── baseline-confusion-matrix.webp
```

## Reproducibility

To reproduce the analysis:

1. Clone this repository.

   ```bash
   git clone https://github.com/YOUR-USERNAME/hotel-booking-cancellation-prediction.git
   ```

2. Navigate to the project directory.

   ```bash
   cd hotel-booking-cancellation-prediction
   ```

3. Install the required dependencies.

   ```bash
   pip install -r requirements.txt
   ```

4. Open the notebook.

   ```bash
   jupyter notebook
   ```

5. Run the notebook sequentially from beginning to end.

The notebook retrieves the dataset from its public source, so an active internet connection is required.

## Key Takeaways

This project explores several important aspects of practical machine learning:

- The importance of preprocessing and handling invalid data.
- How scaling affects distance-based algorithms.
- The challenges associated with increasing feature dimensionality.
- How feature extraction and construction can enrich data representations.
- Why multiple feature-selection techniques may produce different rankings.
- The importance of preventing data leakage and maintaining appropriate evaluation procedures.

The overall analysis highlights that effective machine learning is not simply about choosing an algorithm. Data quality, feature representation, preprocessing, and evaluation design are equally important.

---

<p align="center">
  <strong>Author: Prantika Biswas</strong>
</p>
