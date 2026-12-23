"""
HR Employee Data Cleaning and Validation
Run: python hr_data_cleaning.py
Requirements: pandas, numpy, openpyxl
"""
import pandas as pd
import numpy as np
import re

INPUT_FILE = "hr_employee_raw.csv"
OUTPUT_FILE = "hr_employee_cleaned.csv"

df = pd.read_csv(INPUT_FILE)
print("Initial shape:", df.shape)

# 1. Standardize text fields: remove extra spaces and normalize capitalization.
for col in ["Employee_ID", "Employee_Name"]:
    df[col] = df[col].astype("string").str.strip()
df["Employee_ID"] = df["Employee_ID"].str.upper()

for col in ["Department", "Job_Title", "Work_Location"]:
    df[col] = df[col].astype("string").str.strip().str.title()

# 2. Standardize category labels.
df["Gender"] = df["Gender"].astype("string").str.strip().str.lower().replace({
    "f": "female", "m": "male"
})
gender_map = {
    "female": "Female", "male": "Male",
    "non-binary": "Non-binary", "prefer not to say": "Prefer not to say"
}
df["Gender"] = df["Gender"].replace(gender_map)

df["Employment_Status"] = (
    df["Employment_Status"].astype("string").str.strip().str.lower()
    .replace({"active": "Active", "on leave": "On Leave", "resigned": "Resigned"})
)

# 3. Convert types; invalid date strings become missing (NaT).
df["Date_of_Joining"] = pd.to_datetime(df["Date_of_Joining"], errors="coerce", dayfirst=True)
for col in ["Age", "Annual_Salary_INR", "Performance_Rating"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Remove duplicate employee records using the unique Employee_ID.
df = df.drop_duplicates(subset=["Employee_ID"], keep="first").copy()

# 5. Validate plausible ranges; invalid values are treated as missing.
df.loc[~df["Age"].between(18, 65), "Age"] = np.nan
df.loc[df["Annual_Salary_INR"] <= 0, "Annual_Salary_INR"] = np.nan
df.loc[~df["Performance_Rating"].between(1, 5), "Performance_Rating"] = np.nan

# 6. Validate email syntax. Invalid emails are left blank rather than guessed.
email_pattern = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$"
valid_email = df["Email"].astype("string").str.match(email_pattern, na=False)
df.loc[~valid_email, "Email"] = pd.NA

# 7. Impute numeric and categorical missing values.
# Median is robust to skewed salary distributions; mode is used for categories.
for col in ["Age", "Annual_Salary_INR", "Performance_Rating"]:
    df[col] = df[col].fillna(df[col].median())

for col in ["Gender", "Department", "Employment_Status", "Work_Location", "Job_Title"]:
    mode = df[col].mode(dropna=True)
    if not mode.empty:
        df[col] = df[col].fillna(mode.iloc[0])

# 8. Export consistent formats.
df["Date_of_Joining"] = df["Date_of_Joining"].dt.strftime("%Y-%m-%d")
df["Age"] = df["Age"].round().astype(int)
df["Annual_Salary_INR"] = df["Annual_Salary_INR"].round().astype(int)
df["Performance_Rating"] = df["Performance_Rating"].round().astype(int)
df.to_csv(OUTPUT_FILE, index=False)

# 9. Validation checks and summary.
assert df["Employee_ID"].is_unique, "Employee IDs must be unique."
assert df["Age"].between(18, 65).all(), "Age outside accepted range."
assert df["Annual_Salary_INR"].gt(0).all(), "Salary must be positive."
assert df["Performance_Rating"].between(1, 5).all(), "Rating must be 1-5."

print("Cleaned shape:", df.shape)
print("Duplicate IDs:", df["Employee_ID"].duplicated().sum())
print("Missing values by column:\\n", df.isna().sum())
print("Department summary:\\n", df.groupby("Department").agg(
    employee_count=("Employee_ID", "count"),
    average_salary=("Annual_Salary_INR", "mean"),
    average_rating=("Performance_Rating", "mean")
).round(2))
print("Saved:", OUTPUT_FILE)
