import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


url = "https://raw.githubusercontent.com/selva86/datasets/master/Auto.csv"


df = pd.read_csv(url)

print("First 5 rows:")
print(df.head())


if 'name' in df.columns:
    df = df.drop('name', axis=1)


df['horsepower'] = pd.to_numeric(df['horsepower'], errors='coerce')
df['horsepower'].fillna(df['horsepower'].mean(), inplace=True)


X = df.drop('mpg', axis=1)
y = df['mpg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

# Score
print("\nModel Performance")
print("R2 Score:", r2_score(y_test, y_pred))

