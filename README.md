# USA Housing Price Prediction Using Regression Models

This repository contains machine learning laboratory work performed on the **USA Housing dataset**. The project explores housing data, preprocesses outliers, and builds multiple regression models to predict house prices.

## Project Overview

The notebook demonstrates a complete introductory regression workflow:

- Loading and inspecting the dataset
- Exploratory data analysis
- Correlation analysis
- Outlier detection and removal using the IQR method
- Simple Linear Regression
- Multiple Linear Regression
- Ridge Regression with hyperparameter tuning
- Lasso Regression with hyperparameter tuning
- Model evaluation using regression metrics
- House-price prediction from user-provided inputs

## Dataset Features

The notebook uses the following numerical features:

- `Avg. Area Income`
- `Avg. Area House Age`
- `Avg. Area Number of Rooms`
- `Avg. Area Number of Bedrooms`
- `Area Population`

The target variable is:

- `Price`

The `Address` column is removed because it is a text identifier and is not used by the regression models.

## Exploratory Data Analysis

The notebook includes:

- Dataset preview using `head()` and `tail()`
- Dataset information and descriptive statistics
- Correlation heatmap
- Price box plot
- Average-area-income box plot
- Average-area-income distribution histogram
- IQR-based outlier removal for `Price`
- IQR-based outlier removal for `Avg. Area Income`

## Models Implemented

### 1. Simple Linear Regression

Uses only `Avg. Area Income` to predict house prices.

The notebook displays:

- Model intercept
- Model slope
- Regression line
- Actual versus predicted values
- Prediction from a user-entered income value

### 2. Multiple Linear Regression

Uses all five numerical input features to predict house prices.

The notebook displays:

- Regression coefficients
- Actual versus predicted price plot
- Prediction from user-entered feature values

### 3. Ridge Regression

Ridge regression applies L2 regularization.

`GridSearchCV` is used to select the best value of `alpha` from:

```python
[0.001, 0.01, 0.1, 1, 10, 100]
```

### 4. Lasso Regression

Lasso regression applies L1 regularization.

`GridSearchCV` is used to select the best value of `alpha` from the same search space.

## Evaluation Metrics

The regression models are evaluated using:

- Mean Absolute Error (`MAE`)
- Mean Squared Error (`MSE`)
- Root Mean Squared Error (`RMSE`)
- R² Score

## Repository Structure

```text
usa-housing-regression/
├── data/
│   └── USA_Housing.csv
├── notebook/
│   └── USA_Housing_Regression.ipynb
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup

Clone the repository:

```bash
git clone https://github.com/CodeWithShrey-collab/usa-housing-regression.git
cd usa-housing-regression
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebook/USA_Housing_Regression.ipynb
```

## Dataset Path

Place the dataset at:

```text
data/USA_Housing.csv
```

Because the notebook is inside the `notebook` folder, load the dataset using:

```python
df = pd.read_csv("../data/USA_Housing.csv")
```

For `main.py` in the repository root, use:

```python
df = pd.read_csv("data/USA_Housing.csv")
```

## Running the Project

Before pushing the notebook to GitHub:

1. Restart the Jupyter kernel.
2. Run every cell from top to bottom.
3. Resolve any errors.
4. Save the notebook with its generated outputs and plots.

This allows visitors to view the complete experiment directly on GitHub.

## Technologies Used

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Future Improvements

- Standardize features before applying Ridge and Lasso regression
- Compare all models in a single results table
- Add residual-distribution plots
- Build a reusable Scikit-learn pipeline
- Save the trained model using Joblib
- Add a Streamlit interface for interactive house-price prediction

## Author

**Shreyank Nipane**  
B.Tech Computer Science and Engineering  
Artificial Intelligence and Machine Learning
