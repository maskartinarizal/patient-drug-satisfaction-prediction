# Patient Drug Satisfaction Prediction

Predicting whether a patient is **Satisfied** or **Dissatisfied** with a medication from their written review, using TF-IDF text features and three machine learning models: **LinearSVC**, **LightGBM** and **MLP**.

---

## Problem Statement

Online drug reviews contain valuable information about how patients experience a medication, including effectiveness and side effects. Reading thousands of reviews manually is not practical, so this project builds a text classification system that automatically identifies dissatisfied patients. Detecting **Dissatisfied** reviews is especially important because they often describe side effects or treatment failure.

---

## Project Workflow

```mermaid
flowchart LR
    A["Raw Reviews\n(53,766)"] --> B["01: Preprocessing\n& Feature Engineering"]
    B --> C["02: EDA\n& Statistics"]
    B --> D["03: Undersampling\n& 70/30 Split"]
    D --> M1["04: LinearSVC"]
    D --> M2["05: LightGBM"]
    D --> M3["06: MLP"]
    M1 & M2 & M3 --> E["07: Model Comparison"]
```

---

## Dataset

- **Source:** Drug Review Dataset (Drugs.com), file `drugsComTest_raw.csv`
- **Size:** 53,766 patient reviews
- **Target:** `satisfaction_label` — Satisfied (1) if rating ≥ 6, Dissatisfied (0) if rating < 6

More details in [`data/README.md`](data/README.md).

---

## Handling Class Imbalance

The original data was imbalanced (**69.9% Satisfied vs 30.1% Dissatisfied**), which caused models to favour the Satisfied class. Random undersampling of the majority class produced a balanced dataset.

| | Dissatisfied | Satisfied | Total |
|---|---|---|---|
| Original | 16,207 | 37,559 | 53,766 |
| After undersampling | 16,207 | 16,207 | 32,414 |
| Train (70%) | 11,344 | 11,345 | 22,689 |
| Test (30%) | 4,863 | 4,862 | 9,725 |

![Class balance before and after undersampling](assets/figures/03_class_balance_before_after.png)

---

## Text Representation

- **TF-IDF** with the top 5,000 features
- **Unigrams + bigrams** (1–2 word patterns) to capture phrases like *"not effective"* and *"side effect"*
- TF-IDF is fitted **only on the training data** to prevent data leakage

---

## Model 1: LinearSVC

- **Tuning:** `RandomizedSearchCV` with **10-fold cross-validation**, weighted F1 scoring
- **Search space:** `C` = 0.1 / 1 / 10, `class_weight` = None / balanced
- **Best parameters:** `C = 0.1`, `class_weight = None`

| Metric | Baseline | Tuned |
|---|---|---|
| Accuracy | 81.65% | **82.08%** |
| F1-Score | 81.65% | **82.08%** |
| CV F1 (10-fold) | – | 81.82% |
| Dissatisfied Recall | 82% | **82.21%** |
| ROC-AUC | – | **0.903** |

**Key insights:**
- After undersampling, the model is **no longer biased**: precision, recall and F1 are 0.82 for both classes
- Dissatisfied recall improved from **63% (before undersampling) to 82%**
- CV F1 (81.82%) is close to test F1 (82.08%), showing **no overfitting**

![Tuned LinearSVC confusion matrix](assets/figures/04_linearsvc_tuned_confusion_matrix.png)

---

## Model 2: LightGBM

*Coming soon.*

## Model 3: MLP

*Coming soon.*

## Model Comparison

*Coming soon.*

---

## Repository Structure

```text
notebooks/       Jupyter notebooks 01–07 (run in order)
data/            Dataset information
results/         Evaluation metrics (CSV)
assets/figures/  Charts and confusion matrices
```

---

## How to Run

1. Download `drugsComTest_raw.csv` from the dataset source
2. Open the notebooks in **Google Colab** in order (01 → 07)
3. Upload the files each notebook asks for:
   - **01:** `drugsComTest_raw.csv`
   - **02, 03:**`patient_drug_satisfaction_processed.csv` (from 01)
   - **04–06:** `train_data.csv` and `test_data.csv` (from 03)

Required libraries are listed in [`requirements.txt`](requirements.txt).

---

## Team Members

| Name | Role |
|---|---|
| [Maskartina ] | Preprocessing, EDA, Undersampling, LinearSVC |
| [Member 2] | LightGBM |
| [Member 3] | MLP |
