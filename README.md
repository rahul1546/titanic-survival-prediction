# titanic-survival-prediction
Predicting Titanic passenger survival with scikit-learn (Kaggle). Feature engineering and model comparison.

# Titanic Survival Prediction

Predicting which passengers survived the Titanic disaster, using Python and scikit-learn. This is my first end-to-end machine learning project, built for the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic). The focus was on understanding *why* each preprocessing and feature decision was made, and on testing assumptions against the data instead of relying on intuition.

## Problem

Given passenger information (class, sex, age, fare, family, cabin, port of embarkation), predict whether each passenger survived (`Survived` = 1) or not (`Survived` = 0). The training set has 891 labeled passengers and the test set has 418 unlabeled ones.

## Data

The data comes from Kaggle and is not included in this repository, per the competition rules. Download `train.csv` and `test.csv` from the [competition page](https://www.kaggle.com/competitions/titanic/data) and place them in a `data/` folder (or update the paths in the notebook).

## Approach

### 1. Exploration

Before dropping or keeping a column, I checked what the data actually said:

- **Fare**: I initially assumed it was irrelevant. The correlation with survival is about +0.26, the second-strongest numeric signal after `Pclass` (-0.34), so I kept it.
- **Cabin**: 687 of 891 values are missing, so the raw column is unusable. But *having* a cabin on record is informative: survival was about 67% for passengers with a recorded cabin versus about 30% without, and the gap holds within every passenger class, so it is not just a proxy for class.
- **Embarked**: I checked whether the port relates to survival and whether that effect is explained by passenger class (it is partly confounded with `Pclass`).
- **Family size**: I checked survival rate by family size before deciding to combine `SibSp` and `Parch`.
- **Pearson correlation** only captures linear relationships, so weak correlations (for example `Age`) were followed up with group-level checks.

### 2. Preprocessing

All statistics used to fill missing values are **learned from the training set only** and then applied to both sets, to avoid leaking information from the test data.

| Column | Handling |
|---|---|
| `Age` | Filled with the median age of the passenger's title (Mr, Mrs, Miss, Master, ...), with an overall median fallback |
| `Fare` (1 missing in test) | Filled with the train median |
| `Embarked` (2 missing in train) | Filled with the train mode |
| `Name`, `Ticket`, `PassengerId` | Dropped (identifiers with no direct signal) |
| `Sex`, `Embarked` | One-hot encoded (`handle_unknown="ignore"` so unseen categories don't crash the pipeline) |

### 3. Feature engineering

- **`Title`**: extracted from `Name` with a regex. Used to fill missing ages.
- **`HasCabin`**: binary flag for whether a cabin number was recorded.
- **`FamilySize`**: `SibSp + Parch + 1`.

### 4. Modeling

<!-- TODO: fill in after training the model -->
- Models tried: _e.g. logistic regression, random forest, gradient boosting_
- Validation: _e.g. 5-fold stratified cross-validation_

## Results

<!-- TODO: fill in your actual scores -->

| Model | Cross-validation accuracy |
|---|---|
| _baseline_ | _TBD_ |
| _improved model_ | _TBD_ |

Kaggle public leaderboard score: _TBD_

## What I learned

- Check every decision against the data. My intuition about `Fare` was wrong, and a one-line check showed it.
- A weak raw column can hide a strong engineered feature (`Cabin` became `HasCabin`).
- Anything learned from the data (medians, modes, encoders) must be learned on the training set and applied to the test set.
- Pandas aligns on **index labels**: filling test values with a Series computed from train silently used the wrong rows. The code ran without errors and gave wrong results, which is why I now sanity-check imputed values.
- Group statistics are only as reliable as the group is large, so rare categories like `Ms` and `Dr` need handling.

## Repository structure

```
titanic-survival-prediction/
├── titanic-survival-prediction.ipynb   # full analysis and model
├── README.md
├── requirements.txt
└── data/                               # not tracked, download from Kaggle
```

## How to run

```bash
git clone https://github.com/<your-username>/titanic-survival-prediction.git
cd titanic-survival-prediction
pip install -r requirements.txt
jupyter notebook titanic-survival-prediction.ipynb
```

## Tech stack

Python, pandas, NumPy, scikit-learn
