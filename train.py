import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from src.data_preprocessing import preprocess_data
from src.feature_engineering import create_features
from src.train_model import train_models


# ================================
# 1. LOAD DATA
# ================================
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

print("Data loaded")


# ================================
# 2. PREPROCESSING
# ================================
df = preprocess_data(df)


# ================================
# 3. FEATURE ENGINEERING
# ================================
df = create_features(df)


# ================================
# 4. ENCODING
# ================================
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df["education"] = le.fit_transform(df["education"])
df["self_employed"] = le.fit_transform(df["self_employed"])


# ================================
# 5. TARGET FIX
# ================================
df["loan_status"] = df["loan_status"].str.strip().str.lower()
df["loan_status"] = df["loan_status"].map({
    "approved": 1,
    "rejected": 0
})


# ================================
# 6. SPLIT
# ================================
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ================================
# 7. SCALING
# ================================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ================================
# 8. TRAIN MODELS (from src)
# ================================
lr, rf = train_models(X_train, y_train, X_train_scaled)

print("Models trained")


# ================================
# 9. EVALUATION
# ================================
# ================================
# EVALUATION (COMPARE MODELS)
# ================================

lr_pred = lr.predict(X_test_scaled)
rf_pred = rf.predict(X_test)

print("\nModel Comparison:")

print("\nLogistic Regression Accuracy:",
      accuracy_score(y_test, lr_pred))

print("Random Forest Accuracy:",
      accuracy_score(y_test, rf_pred))

# ================================
# 10. SAVE
# ================================
joblib.dump(rf, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved successfully!")