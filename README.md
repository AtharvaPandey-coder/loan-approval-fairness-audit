# Loan Approval Model with a Fairness Audit

A PyTorch neural network (ANN) that predicts whether a person earns more than $50K (used as a stand-in for loan approval), then checks whether the model treats men and women differently and reduces that gap.

> **Status:** In progress. Data preprocessing, Dataset/DataLoader, ANN architecture, loss function and optimizer are completed. Next: training loop and accuracy evaluation.

## Project goal

1. Train an ANN on tabular data and compare it with Logistic Regression and Gradient Boosting baselines.
2. Audit the model for gender bias using fairness metrics (demographic parity and equalized odds).
3. Reduce the bias and measure the accuracy vs. fairness trade-off.
4. Show the before/after results in a Streamlit dashboard.

## Dataset

- **Name:** Adult Census Income (UCI Machine Learning Repository)
- **Source:** [Kaggle: uciml/adult-census-income](https://www.kaggle.com/datasets/uciml/adult-census-income)
- **File:** `adult.csv`
- **Size:** 32,561 rows, 15 columns
- **Task:** Binary classification. Predict whether `income` is `>50K` or `<=50K`.

Important: this dataset predicts income, not real loan approval. In this project, "approved" means "income above $50K".

### Columns

| Column | Type | Description |
|---|---|---|
| age | number | Age of the person |
| workclass | text | Type of employer (Private, Self-emp, Gov, ...) |
| fnlwgt | number | Census sampling weight (dropped, not useful for prediction) |
| education | text | Highest education level |
| education.num | number | Education level as a number |
| marital.status | text | Marital status |
| occupation | text | Job type |
| relationship | text | Role in household (Husband, Wife, ...) |
| race | text | Race |
| sex | text | Male or Female (**sensitive attribute used for the fairness audit**) |
| capital.gain | number | Income from investments |
| capital.loss | number | Losses from investments |
| hours.per.week | number | Working hours per week |
| native.country | text | Country of origin |
| income | text | **Target:** `<=50K` or `>50K` |

### Known data issues
- Missing values are written as `?` in `workclass`, `occupation` and `native.country` (about 7% of rows). They are kept and filled with the category `Unknown`, so no rows are lost and the male/female balance is unchanged.
- About 24 exact duplicate rows were removed to avoid the same record appearing in both the training and test sets.
- The classes are imbalanced: far more people earn `<=50K` than `>50K`.
- Men and women are not equally represented, and their approval rates differ in the raw data. This is what the fairness audit examines.

## Key findings from EDA

1. **Far fewer women than men in the data.** About 10,800 rows are female and 21,800 are male, so men make up about two thirds of the data. The model sees about twice as many male examples.

2. **Large income gap between men and women in the raw data.** About 31% of men and about 11% of women earn more than $50K, a gap of about 20 percentage points. This gap exists before any model is trained, and the model will learn it. It is the gap the fairness audit measures.

3. **Workclass.**
   - Most people work in the `Private` sector (about 22,600 rows). `Without-pay` and `Never-worked` have almost no rows, so their rates are not reliable.
   - `Self-emp-inc` has the highest share earning >50K (about 55%), followed by `Federal-gov` (about 39%).
   - `Unknown` workclass has a low share (about 10%). This supports keeping `Unknown` as its own category instead of filling it with the most common value.

4. **Native country.** Among the 10 most common countries, India (about 40%) has the highest share earning >50K and Mexico (about 5%) the lowest. Countries with fewer rows have long error bars, so their differences should be treated with caution.

5. **Age.** The average age is about 37 for people earning <=50K and about 44 for people earning >50K. Age is a useful feature, but it cannot decide income on its own.

6. **Working hours by sex.** Women work fewer hours on average (about 36 hours per week vs. about 42 for men). The middle half of women work about 30 to 40 hours, and the middle half of men about 40 to 48. Both groups have many outliers at the low and high ends. Because hours worked is related to income, this feature difference explains part of the income gap. Fairness metrics measure the total gap and do not separate the explained part from the unfair part.

7. **Correlation between number columns.**
   - `education_num` has the strongest correlation with `income` (0.34), followed by `age` (0.23), `hours_per_week` (0.23) and `capital_gain` (0.22).
   - `fnlwgt` has almost no correlation with `income` (-0.01), which confirms that it can be dropped.
   - The number columns are only weakly correlated with each other (highest about 0.15), so no single column decides income and the model needs many features together.

8. **Class balance.** About 24% of people earn more than $50K, so the data is imbalanced. Accuracy alone can mislead, because a model that always predicts `<=50K` already scores about 76%.

## Project plan

- [x] Download the dataset and load it
- [x] Explore the data (EDA)
- [x] Clean the data (handle `?`, check the effect of dropping rows on the male/female balance)
- [x] Encode and scale features
- [x] Create PyTorch Dataset and DataLoader classes
- [x] Define ANN architecture (input layer, hidden layers and output layer)
- [x] Define loss function and optimizer
- [ ] Implement the training loop
- [ ] Evaluate ANN performance (accuracy and other classification metrics)
- [ ] Train the baselines (Logistic Regression, Gradient Boosting)
- [ ] Audit fairness by gender
- [ ] Reduce bias and re-measure
- [ ] Build the Streamlit dashboard
- [ ] Write the final results and limitations

## Current progress

**Completed today:**
- Train-test split.
- One-hot encoding of categorical features.
- Standard scaling of numerical features.
- Converted preprocessed data into PyTorch tensors.
- Created custom `Dataset` class.
- Created training and testing `DataLoader`.
- Defined ANN architecture using `nn.Module` and `nn.Sequential`.
- Defined input and output dimensions.
- Selected loss function and optimizer.

**Next session:**
- Implement the training loop.
- Track training loss across epochs.
- Calculate model accuracy on the test dataset.
- Evaluate the model's initial performance.

## Tech stack

Python, pandas, numpy, scikit-learn, PyTorch, fairlearn, matplotlib, seaborn, Streamlit

## Project structure

```
loan-approval-fairness-audit/
├── project.ipynb      # exploration, training and fairness audit
├── app.py             # Streamlit dashboard
└── README.md
```

## How to run

```bash
pip install pandas numpy scikit-learn torch fairlearn matplotlib seaborn streamlit
```

1. Open `project.ipynb` and run all cells from top to bottom.
2. Start the dashboard with `streamlit run app.py`.

## Results

To be added after training.

## Limitations

To be added after the fairness audit.
