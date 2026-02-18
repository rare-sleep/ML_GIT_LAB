import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("dataset.csv")

# Features and target
X = data[["size", "bedrooms", "age"]]
y = data["price"]

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Linear Regression Model
model = LinearRegression()
model.fit(X_scaled, y)

# Model Accuracy
score = model.score(X_scaled, y)
print("Model Accuracy:", score)

