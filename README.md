# Patient Drug Satisfaction Prediction

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-9ACD32)](https://lightgbm.readthedocs.io/)
[![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebooks-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

![Model 1](https://img.shields.io/badge/Model%201-LinearSVC-blue)
![Model 2](https://img.shields.io/badge/Model%202-LightGBM-green)
![Model 3](https://img.shields.io/badge/Model%203-MLP-orange)

Predicting whether a patient is **Satisfied** or **Dissatisfied** with a medication from their written review, using TF-IDF text features and three machine learning models: **LinearSVC**, **LightGBM** and **MLP**.

**Course:** STINK3024 Machine Learning 

> [!TIP]
> **Best model: Tuned LinearSVC** · 82.08% accuracy · 0.903 ROC-AUC · 82.21% Dissatisfied recall · ranked 1st of 3 models (MCDM score 96.08 / 100). Undersampling raised its Dissatisfied recall from **63% → 82%**.

---

## Introduction & Problem Statement

Online drug-review platforms such as Drugs.com and WebMD have become a large source of patient-generated information, where patients describe perceived effectiveness, side effects and overall satisfaction with their medications. Randomised controlled trials (RCTs) remain the standard for evaluating drug efficacy and safety, but they are conducted in selected populations, under controlled conditions and over limited periods. Patient reviews can therefore **complement conventional evidence** by documenting medication experiences in real-world use (Dong et al., 2025). Online patient medication reviews have also been shown to correlate moderately with a validated treatment-satisfaction questionnaire (Kim et al., 2025).

However, turning these reviews into a reliable satisfaction prediction is difficult in practice:

1. **Unstructured and noisy text:** each review pairs a numerical rating with free text that varies in length, detail and language, and contains HTML symbols and negations (*"not effective"*, *"no side effects"*).
2. **Class imbalance:** ratings are skewed towards satisfaction (`69.9%` Satisfied vs `30.1%` Dissatisfied), so models tend to favour the majority class.
3. **Missing dissatisfied patients is costly:** dissatisfied reviews often describe adverse reactions or treatment failure, so **Dissatisfied recall** matters as much as overall accuracy.
4. **Risk of target leakage:** the satisfaction label is derived from `rating`, so rating must never be used as an input feature.

**Objectives:**

- Preprocess the `drugsComTest_raw.csv` dataset and represent reviews with TF-IDF (unigrams + bigrams)
- Handle class imbalance with **random undersampling** and evaluate on a stratified `70/30` split
- Train and tune **LinearSVC**, **LightGBM** and **MLP** using **10-fold cross-validation**
- Compare models using accuracy, F1, Dissatisfied recall, ROC-AUC and learning curves to select the best model

> [!NOTE]
> This system predicts the satisfaction that patients **express** in their reviews. It does not establish or rank the clinical effectiveness or safety of any medication.

---

## Project Workflow

```mermaid
flowchart LR
    A["Raw Reviews\n(53,766)"] --> B["01: Preprocessing\nText Cleaning + TF-IDF"]
    B --> C["02: EDA\nStatistics & Charts"]
    B --> D["03: Undersampling\n53,766 -> 32,414"]
    D --> E["70/30 Stratified Split\nTrain 22,689 / Test 9,725"]
    E --> M1["04: LinearSVC"]
    E --> M2["05: LightGBM"]
    E --> M3["06: MLP"]
    M1 & M2 & M3 --> F["07: Model Comparison\nROC-AUC, Learning Curves\n& Best Model Selection"]
```

1. **Preprocessing & Feature Engineering (`01`):** Handle missing conditions, remove duplicate IDs, clean review text (HTML, punctuation, lowercase), label reviews as Satisfied (rating ≥ 6) or Dissatisfied, and build TF-IDF features while keeping negation words like *"not"* and *"no"*.
2. **Exploratory Data Analysis (`02`):** Summary statistics, rating and satisfaction distributions, top drugs and conditions, review length comparison, correlation analysis and the most important TF-IDF terms per class.
3. **Undersampling & Split (`03`):** Fix the `70/30` class imbalance by randomly removing `21,352` Satisfied reviews, then perform a stratified `70/30` split with `random_state=42`. The same train and test files are used by every model.
4. **Model Training (`04`–`06`):** Train LinearSVC, LightGBM and MLP, each tuned with `RandomizedSearchCV` using **10-fold cross-validation**.
5. **Model Comparison (`07`):** Compare all models on the same `9,725` test reviews using Accuracy, F1, Dissatisfied Recall, ROC-AUC curves and learning curves to select the best model.

---

## Dataset

- **Source:** Drug Review Dataset (Drugs.com), file `drugsComTest_raw.csv`
- **Size:** 53,766 patient reviews
- **Target:** `satisfaction_label` — Satisfied (1) if rating ≥ 6, Dissatisfied (0) if rating < 6

More details in [`data/README.md`](data/README.md).

---

## Key EDA Findings

- **Ratings are polarised:** most reviews are either 10 or 1 (mean `6.98`, median `8`)
- **Imbalanced target:** `69.9%` Satisfied vs `30.1%` Dissatisfied
- **Birth Control dominates** with `9,648` reviews, followed by Depression (`3,095`) and Pain (`2,100`)
- **Review length does not predict rating** (`r = 0.03`), so the *words used* matter more than *how much* is written
- **Words that separate the two classes:** satisfied patients write *"works"*, *"great"*, *"no effects"*, while dissatisfied patients write *"not"*, *"worse"*, *"bleeding"*, *"not recommend"*. This is why bigrams and keeping negation words are important.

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

## Model Selection (Literature Review)

| Model | Approach | Justification |
|---|---|---|
| **LinearSVC** | Linear Support Vector Machine | Garg (2021) reported up to 93% accuracy with LinearSVC + TF-IDF on Drugs.com reviews, outperforming Decision Tree, Random Forest and Naïve Bayes. It finds a maximum-margin hyperplane in high-dimensional sparse feature spaces. |
| **LightGBM** | Tree-based gradient boosting | Balakrishnan & Sobya (2024) found LightGBM performed strongly on UCI drug review data with TF-IDF features. Leaf-wise tree growth and histogram-based splitting capture non-linear patterns efficiently. |
| **MLP** | Feedforward neural network | Vijayaraghavan & Basu (2020) studied MLP alongside Naïve Bayes, Logistic Regression and SVM on UCI drug reviews (Birth Control, Depression, Pain), providing a neural network perspective. |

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

<p align="center">
  <img src="assets/figures/04_linearsvc_baseline_confusion_matrix.png" width="45%" alt="Baseline LinearSVC" />
  <img src="assets/figures/04_linearsvc_tuned_confusion_matrix.png" width="45%" alt="Tuned LinearSVC" />
</p>
<p align="center"><i>Left: Baseline · Right: Tuned</i></p>

---

## Model 2: LightGBM

- **Tuning:** `RandomizedSearchCV` with **10-fold cross-validation**, weighted F1 scoring
- **Search space:** `n_estimators` = 100 / 200 / 300, `learning_rate` = 0.05 / 0.1, `num_leaves` = 15 / 31, `max_depth` = −1 / 10, `class_weight` = None / balanced
- **Best parameters:** `n_estimators = 300`, `learning_rate = 0.1`, `num_leaves = 15`, `max_depth = -1`, `class_weight = balanced`

| Metric | Baseline | Tuned |
|---|---|---|
| Accuracy | **82.71%** | 81.83% |
| F1-Score | **82.71%** | 81.83% |
| CV F1 (10-fold) | – | 81.10% |
| Dissatisfied Recall | 83% | **82.54%** |
| ROC-AUC | – | 0.8995 |

**Key insights:**

- LightGBM achieved the **highest Dissatisfied recall** of all tuned models (82.54%), detecting 4,014 of 4,863 dissatisfied reviews
- The **baseline outperformed the tuned model** (82.71% vs 81.83%): random search tried only 6 of the 48 combinations, and the setting with the best cross-validation score did not transfer best to the test set
- It showed the **largest overfitting gap** (8.95%), as leaf-wise trees memorise small training sets

<p align="center">
  <img src="assets/figures/05_lightgbm_baseline_confusion_matrix.png" width="45%" alt="Baseline LightGBM" />
  <img src="assets/figures/05_lightgbm_tuned_confusion_matrix.png" width="45%" alt="Tuned LightGBM" />
</p>
<p align="center"><i>Left: Baseline · Right: Tuned</i></p>

---

## Model 3: MLP

- **Tuning:** `RandomizedSearchCV` with **10-fold cross-validation**, weighted F1 scoring
- **Search space:** `hidden_layer_sizes` = (50,) / (100,) / (100, 50), `activation` = relu / tanh, `alpha` = 0.0001 / 0.001, `learning_rate_init` = 0.001 / 0.01
- **Best parameters:** `hidden_layer_sizes = (50,)`, `activation = tanh`, `alpha = 0.001`, `learning_rate_init = 0.001`

| Metric | Baseline | Tuned |
|---|---|---|
| Accuracy | 82.16% | 82.07% |
| F1-Score | **82.16%** | 82.06% |
| CV F1 (10-fold) | – | 81.69% |
| Dissatisfied Recall | **83%** | 79.60% |
| ROC-AUC | – | 0.9029 |

**Key insights:**

- Tuned MLP is almost **tied with LinearSVC** on accuracy (82.07% vs 82.08%) and ROC-AUC (0.9029 vs 0.9030)
- It has the **lowest Dissatisfied recall** (79.60%) but the highest Satisfied recall (85%), so it leans slightly toward the Satisfied class
- The smallest network with the stronger L2 penalty was selected, showing that a simple architecture is enough for TF-IDF features

<p align="center">
  <img src="assets/figures/06_mlp_baseline_confusion_matrix.png" width="45%" alt="Baseline MLP" />
  <img src="assets/figures/06_mlp_tuned_confusion_matrix.png" width="45%" alt="Tuned MLP" />
</p>
<p align="center"><i>Left: Baseline · Right: Tuned</i></p>

---

## Experiment History: Why We Changed the Approach

Our **first experiment** (Exp 1) used the original imbalanced data with 3-fold CV. It achieved high accuracy, but LinearSVC and MLP **missed over one-third of dissatisfied reviews**, which is risky when these reviews may describe adverse drug reactions.

In the **second experiment** (Exp 2), we applied **random undersampling** and increased tuning to **10-fold cross-validation**.

| Model | Experiment | Accuracy | Weighted F1 | ROC-AUC | Dissatisfied Recall | Dissatisfied F1 |
|---|---|---|---|---|---|---|
| LinearSVC | Exp 1 | 84.22% | 83.63% | 0.9062 | 63.30% | 0.71 |
| | **Exp 2** | 82.08% | 82.08% | 0.9030 | **82.21%** | **0.82** |
| LightGBM | Exp 1 | 82.03% | 82.46% | 0.8985 | 80.71% | 0.73 |
| | **Exp 2** | 81.83% | 81.83% | 0.8995 | **82.54%** | **0.82** |
| MLP | Exp 1 | 84.49% | 84.06% | 0.9081 | 65.92% | 0.72 |
| | **Exp 2** | 82.07% | 82.06% | 0.9029 | **79.60%** | **0.82** |

*Exp 1: imbalanced data, 3-fold CV, 16,130 test reviews · Exp 2: undersampled data, 10-fold CV, 9,725 test reviews*

Overall accuracy dropped by about 0.2–2.4 percentage points, but all three models now perform **equally well on both classes** (F1 = 0.82 for each class). Dissatisfied recall rose from 63.30% to 82.21% for LinearSVC and from 65.92% to 79.60% for MLP. The best model also changed: MLP ranked first in Experiment 1, while LinearSVC ranks first in Experiment 2.

---

## Model Comparison

All three tuned models are evaluated on the **same `9,725` balanced test reviews**.

### Overall Metrics

| Metric | Tuned LinearSVC | Tuned LightGBM | Tuned MLP | Best |
|---|---|---|---|---|
| Accuracy | **82.08%** | 81.83% | 82.07% | LinearSVC |
| Precision (weighted) | 82.08% | 81.84% | **82.15%** | MLP |
| Recall (weighted) | **82.08%** | 81.83% | 82.07% | LinearSVC |
| F1-Score (weighted) | **82.08%** | 81.83% | 82.06% | LinearSVC |
| CV F1 (10-fold) | **81.82%** | 81.10% | 81.69% | LinearSVC |
| Dissatisfied Recall | 82.21% | **82.54%** | 79.60% | LightGBM |
| ROC-AUC | **0.9030** | 0.8995 | 0.9029 | LinearSVC |

The three models are **very close**: F1 differs by only 0.25 percentage points and ROC-AUC by 0.0035.

![Comparative performance bar chart](assets/figures/07_comparison_bar_chart.png)

### Confusion Matrices

![Side-by-side confusion matrices](assets/figures/07_confusion_matrices.png)

| Model | Dissatisfied detected (of 4,863) | Dissatisfied missed | False Dissatisfied alarms |
|---|---|---|---|
| Tuned LinearSVC | 3,998 | 865 | 878 |
| Tuned LightGBM | **4,014** | **849** | 918 |
| Tuned MLP | 3,871 | 992 | **752** |

LightGBM misses the fewest dissatisfied patients, MLP raises the fewest false alarms, and LinearSVC sits in between with the most balanced errors.

### ROC Curves

![ROC curves](assets/figures/07_roc_curves.png)

All three curves lie far above the random baseline (AUC = 0.5). LinearSVC (0.9030) and MLP (0.9029) are practically identical, with LightGBM slightly lower (0.8995).

### Learning Curves

![Learning curves](assets/figures/07_learning_curves.png)

Learning curves use 10-fold cross-validation on 4,084 to 20,420 training samples. The gap between training and validation F1 shows how much each model overfits.

| Model | Train F1 | Validation F1 | Gap (at 20,420 samples) |
|---|---|---|---|
| Tuned LinearSVC | 0.8634 | 0.8183 | **4.50%** |
| Tuned LightGBM | 0.9010 | 0.8115 | 8.95% |
| Tuned MLP | 0.8681 | 0.8171 | 5.10% |

LinearSVC generalises best. LightGBM starts with a very large gap (22.80% at 4,084 samples) that narrows as data grows but stays the widest.

### Best Model Selection (Multi-Criteria Decision Matrix)

Each model is scored on four criteria, min-max normalised to 0–1 and weighted:

`Composite = 100 × [0.35 × F1 + 0.35 × Dissatisfied Recall + 0.15 × ROC-AUC + 0.15 × Stability]`

where **Stability = 1 − (Train F1 − Validation F1)**.

| Model | F1 | Dissatisfied Recall | ROC-AUC | Train–Val Gap | Composite Score | Rank |
|---|---|---|---|---|---|---|
| **Tuned LinearSVC** | 0.8208 | 0.8221 | 0.9030 | 4.50% | **96.08** | **1** |
| Tuned MLP | 0.8206 | 0.7960 | 0.9029 | 5.10% | 59.37 | 2 |
| Tuned LightGBM | 0.8183 | 0.8254 | 0.8995 | 8.95% | 35.00 | 3 |

> [!IMPORTANT]
> **Best model: Tuned LinearSVC.** It is best or tied-best on F1, ROC-AUC and stability, and second on Dissatisfied recall. It is also the fastest and most interpretable model. Because min-max scaling stretches small differences to the full 0–100 range, the scores should be read with the actual spread: the models differ by less than one percentage point on F1 and ROC-AUC. For screening where missing a dissatisfied patient matters most, **LightGBM** is the alternative (highest Dissatisfied recall).

---

## Notebooks

| # | Notebook | Description | Colab |
|---|---|---|---|
| `01` | [`01_Data_Preprocessing_and_Feature_Engineering.ipynb`](notebooks/01_Data_Preprocessing_and_Feature_Engineering.ipynb) | Text cleaning, satisfaction labels, feature engineering & TF-IDF | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maskartinarizal/patient-drug-satisfaction-prediction/blob/main/notebooks/01_Data_Preprocessing_and_Feature_Engineering.ipynb) |
| `02` | [`02_EDA_and_Statistics.ipynb`](notebooks/02_EDA_and_Statistics.ipynb) | Summary statistics, charts, correlation & TF-IDF term analysis | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maskartinarizal/patient-drug-satisfaction-prediction/blob/main/notebooks/02_EDA_and_Statistics.ipynb) |
| `03` | [`03_Undersampling_and_Split.ipynb`](notebooks/03_Undersampling_and_Split.ipynb) | Random undersampling (`53,766 -> 32,414`) & stratified `70/30` split | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maskartinarizal/patient-drug-satisfaction-prediction/blob/main/notebooks/03_Undersampling_and_Split.ipynb) |
| `04` | [`04_LinearSVC.ipynb`](notebooks/04_LinearSVC.ipynb) | Baseline + tuned LinearSVC (`10-fold CV`) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maskartinarizal/patient-drug-satisfaction-prediction/blob/main/notebooks/04_LinearSVC.ipynb) |
| `05` | [`05_LightGBM.ipynb`](notebooks/05_LightGBM.ipynb) | Baseline + tuned LightGBM (`10-fold CV`) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maskartinarizal/patient-drug-satisfaction-prediction/blob/main/notebooks/05_LightGBM.ipynb) |
| `06` | [`06_MLP.ipynb`](notebooks/06_MLP.ipynb) | Baseline + tuned MLP (`10-fold CV`) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maskartinarizal/patient-drug-satisfaction-prediction/blob/main/notebooks/06_MLP.ipynb) |
| `07` | [`07_Model_Comparison.ipynb`](notebooks/07_Model_Comparison.ipynb) | Metrics table, ROC curves, learning curves & best model selection | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/maskartinarizal/patient-drug-satisfaction-prediction/blob/main/notebooks/07_Model_Comparison.ipynb) |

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
   - **02, 03:** `patient_drug_satisfaction_processed.csv` (from 01)
   - **04–06:** `train_data.csv` and `test_data.csv` (from 03)
   - **07:** `train_data.csv`, `test_data.csv` and the saved models `best_svc.pkl`, `best_lgbm.pkl`, `best_mlp.pkl` (from 04–06)

Required libraries are listed in [`requirements.txt`](requirements.txt).

---

## Limitations & Future Work

- **TF-IDF lacks context:** it cannot fully understand phrasing like *"not bad"* or sarcasm. Future work could use transformer models such as BioBERT or ClinicalBERT.
- **Undersampling discards data:** 21,352 Satisfied reviews were removed. Alternatives such as SMOTE or class weighting could keep all data.
- **Balanced test set:** the 50/50 test set evaluates both classes fairly but does not reflect the real-world 70/30 distribution.
- **Limited vocabulary:** capping TF-IDF at 5,000 features may drop rare drug names and medical terms.

---

## Team Members

| Name | Matric No. | Role |
|---|---|---|
| Maskartina binti Muhammad Rizal | 307558 | Preprocessing, EDA, Undersampling, LinearSVC, GitHub |
| Siti Syazwana binti Musnaruzimi | 306769 | Model comparison, ROC curves, learning curves, MCDM |
| Farah Aufa binti Abd Razak | 306967 | LightGBM and MLP training, tuning and evaluation |

**Lecturer:** Prof. Madya Dr. Farzana binti Kabir Ahmad

---

## References

- Balakrishnan, S., & D, S. (2024). Leveraging text mining for drug recommendation system. *International Journal of Engineering Trends and Technology, 72*(10), 140–148. https://doi.org/10.14445/22315381/ijett-v72i10p114
- Dong, F., Guo, W., Liu, J., Patterson, T. A., & Hong, H. (2025). Pharmacovigilance in the digital age: Gaining insight from social media data. *Experimental Biology and Medicine, 250*, 10555. https://doi.org/10.3389/ebm.2025.10555
- Garg, S. (2021). Drug recommendation system based on sentiment analysis of drug reviews using machine learning.
- Gräßer, F., Kallumadi, S., Malberg, H., & Zaunseder, S. (2018). Aspect-based sentiment analysis of drug reviews applying cross-domain and cross-data learning. *Proceedings of the 2018 International Conference on Digital Health*, 121–125. https://doi.org/10.1145/3194658.3194677
- Kim, D. H., Yang, T., Noh, Y., & Hong, S. H. (2025). Validity of online patient medication reviews and ratings (PMRRs) for treatment satisfaction with medication therapy among older adults with antihypertensive medications. *Healthcare, 13*(22), 2918. https://doi.org/10.3390/healthcare13222918
- Vijayaraghavan, S., & Basu, D. (2020). Sentiment analysis in drug reviews using supervised machine learning algorithms.
