import pandas as pd
import numpy as np

# Set random seed for reproducibility (change this to get different data each run)
np.random.seed(42)

# Number of students
num_students = 200

# Generate realistic student data
data = {
    "Attendance": np.random.randint(30, 100, num_students),  # Attendance percentage (30-100)
    "GPA": np.round(np.random.uniform(1.5, 4.0, num_students), 2),  # GPA (1.5-4.0)
    "Assignments": np.random.randint(20, 100, num_students),  # Assignment completion % (20-100)
    "StudyHours": np.random.randint(0, 8, num_students),  # Weekly study hours (0-8)
}

# Generate Dropout column based on logical patterns
# Higher attendance, GPA, assignments, and study hours = lower dropout risk
dropout = []
for i in range(num_students):
    # Calculate risk score (higher score = higher dropout risk)
    risk_score = (
        (100 - data["Attendance"][i]) * 0.4 +  # Low attendance = higher risk
        (4.0 - data["GPA"][i]) * 0.4 +  # Low GPA = higher risk
        (100 - data["Assignments"][i]) * 0.2  # Low assignment completion = higher risk
    )
    
    # Create thresholds to ensure mix of both classes
    # Approximately 40% high risk students
    threshold = 45
    
    # Convert to binary (0 = Low Risk, 1 = High Risk)
    dropout.append(1 if risk_score > threshold else 0)

data["Dropout"] = dropout

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
df.to_csv("dataset.csv", index=False)

print("Dataset generated successfully!")
print(f"Total students: {len(df)}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nDataset shape: {df.shape}")
print(f"\nDropout distribution:")
print(df["Dropout"].value_counts())
