# SIFT: Fake News Classifier (ISOT dataset)
BTCS 510-18 Programming in Python | PCTE Institute of Engineering & Technology
Students: Rashmi (2445869), Bavneet (2445837) | Submitted to: Ms. Ishatpreet Kaur

## What it does
Classifies news text as *likely real* or *likely fake* with a probability, using TF-IDF (1-2 word n-grams) and four
classifiers (Naive Bayes, Logistic Regression, Linear SVM, Random Forest). Includes leakage control
(removes the "(Reuters)" tag, drops `subject`/`date`), 5-fold cross-validation, ROC/confusion matrices,
a with/without-leakage ablation, influential-word analysis, a saved model and a prediction function.
The model recognises writing style of the dataset's sources; it does NOT fact-check.

## Dataset
ISOT Fake News Dataset (Ahmed, Traore & Saad, 2017) via Kaggle:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
Download `True.csv` and `Fake.csv` into `data/` (the notebook also tries `kagglehub` automatically).

## Install and run
```
python -m venv venv && venv\Scripts\activate     # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
jupyter notebook Fake_News_Classifier.ipynb       # then Kernel > Restart & Run All
```
Google Colab: upload the notebook and the two CSVs to `data/`, run all cells.
Runtime: a few minutes; Random Forest + cross-validation is the slowest part (set `RF_TREES = 50` in cell 1 to speed up).

## Outputs (created in `outputs/`)
`figures/*.png`, `cleaning_summary.csv`, `model_comparison.csv`, `cross_validation.csv`, `leakage_ablation.csv`,
`top_real_terms.csv`, `top_fake_terms.csv`, `sift_logreg_pipeline.joblib`.

## Using the saved model
```python
import joblib, re
model = joblib.load("outputs/sift_logreg_pipeline.joblib")
# use predict_news() from the notebook (cleans text, then model.predict_proba)
```

## Individual contribution (edit before submission)
- Rashmi (2445869): _e.g., data loading, cleaning, leakage control, EDA_
- Bavneet (2445837): _e.g., model training, evaluation, cross-validation, prediction function, report_
Both members understand and can explain the whole project.
