# 🏦 Bank Customer Churn: Feature Importance Analysis & Model Interpretation

## 📌 Overview
This project analyzes bank customer data to predict churn (attrition) and interpret which features drive customer departure decisions. Beyond building classification models, the focus is on model interpretability — understanding *why* customers churn and translating those findings into actionable business strategies for the retention team.

## 🎯 Objectives
- Explore customer demographics and behavioral patterns related to churn
- Apply statistical testing to validate meaningful relationships in the data
- Build and compare multiple classification models with a baseline benchmark
- Perform feature importance analysis and model interpretation
- Deliver data-driven business recommendations to reduce attrition

## 📂 Dataset
The dataset contains bank customer records including demographics, account activity, and churn status:

| Feature | Type | Description |
|---|---|---|
| `user_id` | ID | Unique customer identifier (dropped before modelling) |
| `attrition_flag` | Target | Churn status: Existing Customer / Attrited Customer |
| `customer_age` | Numerical | Customer age in years |
| `gender` | Categorical | Gender (Male / Female) |
| `education_level` | Categorical | Highest education level attained |
| `income_category` | Categorical | Annual income bracket |
| `months_on_book` | Numerical | Duration of customer relationship (months) |
| `total_relationship_count` | Numerical | Number of products held with the bank |
| `contacts_count_12_mon` | Numerical | Number of contacts in the last 12 months |
| + other behavioral & financial features | Mixed | Transaction activity, credit limits, utilization ratio, etc. |

> **Source:** Bank Customer Churn Dataset — Kaggle

## 🛠️ Tools & Technologies
- Python
- Pandas & NumPy
- Matplotlib / Seaborn
- Scikit-learn
- XGBoost
- SciPy (Statistical Testing)
- Google Colab

## 🔍 Key Analysis Steps

### 1. Data Exploration
- Checked dataset shape, data types, missing values, and duplicates
- Analyzed target variable (`attrition_flag`) distribution — class imbalance review
- Engineered exploratory groupings: `age_group`, `tenure_group`

### 2. Statistical Testing & EDA
- **Independent T-Test** — tested whether age significantly differs between churned and non-churned customers
- **Chi-Square Test + Cramér's V** — measured association between education level and income category
- **Chi-Square Test** — validated whether gender has a significant effect on churn rate
- Visualized churn rate by: age group, education level, gender, tenure, relationship count, and contacts count
- Crosstab heatmaps and stacked bar charts for categorical feature profiling

### 3. Data Preprocessing
- Dropped non-informative columns: `user_id`, helper grouping columns
- Encoded target: Existing Customer = 0, Attrited Customer = 1
- Applied `ColumnTransformer` pipeline:
  - `StandardScaler` on numerical features
  - `OneHotEncoder` (drop first) on categorical features
- Stratified train-test split (80/20) to preserve class balance

### 4. Modelling
Trained 7 classification models benchmarked against a majority-class baseline:

| Model | Notes |
|---|---|
| Baseline (Dummy Classifier) | Always predicts majority class — lower bound |
| Logistic Regression | Linear, interpretable via coefficients |
| Decision Tree | Tree-based, max_depth=10 |
| Random Forest | Ensemble of 100 trees |
| Gradient Boosting | Sequential boosted trees, 100 estimators |
| XGBoost | Optimized gradient boosting |
| Naive Bayes | Probabilistic, Gaussian assumption |
| KNN | Distance-based, k=5 |

### 5. Model Evaluation
Metrics used across all models:
- Accuracy, Precision, Recall, F1-Score
- **ROC-AUC** — primary ranking metric (area under the ROC curve)
- ROC Curve and Precision-Recall Curve for the best model
- Confusion Matrix with absolute counts and percentage breakdowns

### 6. Feature Importance Analysis
- Extracted feature importances from the best tree-based model
- Ranked top 20 features by importance score
- Plotted cumulative importance curve to identify the minimal feature set
- For linear models: absolute coefficient values used as proxy for importance

### 7. Business Value Analysis
- Compared model performance vs. majority-class baseline in terms of:
  - True Positives (churners correctly identified)
  - False Negatives (churners missed — highest business cost)
  - Estimated customer savings from proactive retention intervention

## 📊 Key Insights
- Customers **under 30 years old** show the highest churn rate (20–25%) — confirmed significant by T-Test (p < 0.05)
- **Low-income customers** (< $40K) exhibit higher churn tendency than higher-income segments
- Customers with **fewer products** (total_relationship_count = 1 or 2) churn at significantly higher rates
- **High contact frequency** (5–6 contacts in 12 months) paradoxically correlates with churn — likely indicating unresolved issues
- **Transaction count and amount** are among the top predictors — declining activity is an early churn signal
- Customers with **shorter tenure** are more vulnerable to attrition

## 📈 Business Recommendations
- Implement an **early warning system** monitoring transaction count drops as the primary churn signal
- Proactively reach out to customers with declining activity before they decide to leave
- Apply **cross-selling strategies** to increase the number of products per customer — shown to reduce churn risk
- Optimize contact frequency: 2–3 meaningful interactions per year outperform high-volume outreach
- Design **youth-targeted retention programs** given the elevated churn rate in the under-30 segment
- Review engagement strategy for low-income customers with personalized, value-focused offers

## 📸 Visualizations
<img width="1790" height="1190" alt="téléchargement (5)" src="https://github.com/user-attachments/assets/5b00c0de-bcaa-4858-a631-b974ee175e50" />
<img width="1590" height="1190" alt="téléchargement (6)" src="https://github.com/user-attachments/assets/59e32916-a31f-4a0b-8c2e-c5c48f86bc1b" />


## 🚀 Future Improvements
- Apply SMOTE or class weighting to address class imbalance more explicitly
- Use SHAP values for deeper individual-level prediction explanation
- Perform hyperparameter tuning (GridSearchCV) on the best model
- Build an interactive churn risk dashboard (Streamlit or Power BI)
- Add time-series monitoring to track customer health score over time

## 👤 Author
**Syaibatul Hamdi** — Data Consultant based in France

---
⭐ Feel free to explore and give feedback!
