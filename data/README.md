# Dataset

**Source:** Drug Review Dataset (Drugs.com), UCI Machine Learning Repository / Kaggle — file used: `drugsComTest_raw.csv`

**Link:** https://www.kaggle.com/datasets/jessicali9530/kuc-hackathon-winter-2018

**Size:** 53,766 patient reviews

| Column | Description |
|---|---|
| uniqueID | Review ID |
| drugName | Medication name |
| condition | Medical condition |
| review | Patient review text |
| rating | Rating (1–10) |
| date | Review date |
| usefulCount | Number of users who found the review useful |

## Target Label
- **Satisfied (1):** rating ≥ 6
- **Dissatisfied (0):** rating < 6

## Class Balance
| | Dissatisfied | Satisfied | Total |
|---|---|---|---|
| Original | 16,207 | 37,559 | 53,766 |
| After undersampling | 16,207 | 16,207 | 32,414 |
| Train (70%) | 11,344 | 11,345 | 22,689 |
| Test (30%) | 4,863 | 4,862 | 9,725 |

The dataset CSV is not uploaded because of its size. Download it from the source above.
