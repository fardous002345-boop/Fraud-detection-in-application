import pandas as pd
from sklearn.ensemble import IsolationForest

# Load data
df = pd.read_excel("fraud_detection_applications.xlsx")

# Rule-based fraud flags
df["Rule_Fraud"] = (
    (df["Applications_Count"] > 3) |
    (df["Submission_Hour"] < 5) |
    (df["Age"] > 40)
)

# Convert True/False to labels
df["Rule_Fraud"] = df["Rule_Fraud"].map({True: "Fraud", False: "Normal"})

# ML features
features = df[[
    "Submission_Hour",
    "Age",
    "Experience_Years",
    "Applications_Count"
]]

# Isolation Forest
model = IsolationForest(contamination=0.3, random_state=42)
df["ML_Fraud"] = model.fit_predict(features)
df["ML_Fraud"] = df["ML_Fraud"].map({1: "Normal", -1: "Fraud"})

# Final decision (if either flags fraud)
df["Final_Fraud_Status"] = df.apply(
    lambda x: "Fraud" if (x["Rule_Fraud"] == "Fraud" or x["ML_Fraud"] == "Fraud") else "Normal",
    axis=1
)

# Show results
print(df[["Applicant_ID", "Rule_Fraud", "ML_Fraud", "Final_Fraud_Status"]])
# Save results to Excel
df.to_excel("fraud_detection_results.xlsx", index=False)

print("Results saved to fraud_detection_results.xlsx")