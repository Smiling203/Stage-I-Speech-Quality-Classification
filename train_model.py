import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load processed dataset
df = pd.read_csv("processed_data.csv")

X = df.drop("label", axis=1)
y = df["label"]

# Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Random Forest
# -------------------------
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("===== Random Forest Results =====")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print(confusion_matrix(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

svm_model = SVC()
svm_model.fit(X_train, y_train)

svm_pred = svm_model.predict(X_test)

print("\n===== SVM Results =====")
print("Accuracy:", accuracy_score(y_test, svm_pred))
print(confusion_matrix(y_test, svm_pred))
print(classification_report(y_test, svm_pred))

def recommend_action(prediction):
    if prediction == "noisy_speech":
        return "Apply speech enhancement / denoising model."
    else:
        return "Speech is clean. No enhancement required."

print("\n===== Recommendation Example =====")
sample_prediction = rf_pred[0]
print("Predicted:", sample_prediction)
print("Recommendation:", recommend_action(sample_prediction))

import joblib

joblib.dump(rf_model, "speech_model.pkl")
print("Model saved successfully!")