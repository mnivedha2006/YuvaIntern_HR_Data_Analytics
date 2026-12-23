import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import pearsonr, ttest_ind
from pathlib import Path
from docx import Document
from docx.shared import Inches

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------
BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "hr_employee_cleaned.csv"
CHARTS = BASE / "visualizations"
OUTPUT = BASE / "output"

CHARTS.mkdir(exist_ok=True)
OUTPUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------
df = pd.read_csv(DATA)
print("\nDATASET OVERVIEW")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())

# Match common column name variations automatically
def find_col(candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

age_col = find_col(["Age", "age"])
salary_col = find_col(["Annual_Salary", "Salary", "MonthlyIncome", "Annual Salary", "salary"])
perf_col = find_col(["Performance_Rating", "PerformanceRating", "Performance Rating", "performance_rating"])
dept_col = find_col(["Department", "department"])
gender_col = find_col(["Gender", "gender"])
status_col = find_col(["Employment_Status", "Attrition", "Status", "employment_status"])
loc_col = find_col(["Work_Location", "Location", "work_location"])

num_cols = [c for c in [age_col, salary_col, perf_col] if c is not None]
cat_cols = {
    "Department": dept_col,
    "Gender": gender_col,
    "Employment_Status": status_col,
    "Work_Location": loc_col,
}

# --------------------------------------------------
# 3. DESCRIPTIVE STATISTICS
# --------------------------------------------------
desc_rows = []
for col in num_cols:
    series = pd.to_numeric(df[col], errors="coerce").dropna()
    mode_val = series.mode().iloc[0] if not series.mode().empty else np.nan
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    desc_rows.append({
        "Variable": col,
        "Count": int(series.count()),
        "Mean": round(series.mean(), 2),
        "Median": round(series.median(), 2),
        "Mode": round(mode_val, 2) if pd.notna(mode_val) else np.nan,
        "Std_Dev": round(series.std(), 2),
        "Variance": round(series.var(), 2),
        "Min": round(series.min(), 2),
        "Q1 (25%)": round(q1, 2),
        "Q3 (75%)": round(q3, 2),
        "IQR": round(q3 - q1, 2),
        "Max": round(series.max(), 2),
    })

desc_df = pd.DataFrame(desc_rows)

# --------------------------------------------------
# 4. CORRELATION ANALYSIS
# --------------------------------------------------
corr_matrix = df[num_cols].apply(pd.to_numeric, errors="coerce").corr()
corr_details = []
for i in range(len(num_cols)):
    for j in range(i + 1, len(num_cols)):
        c1, c2 = num_cols[i], num_cols[j]
        pair = df[[c1, c2]].apply(pd.to_numeric, errors="coerce").dropna()
        r, p = pearsonr(pair[c1], pair[c2])
        corr_details.append({
            "Variable_1": c1,
            "Variable_2": c2,
            "Pearson_r": round(r, 4),
            "p_value": round(p, 6),
            "Significant (p < 0.05)": "Yes" if p < 0.05 else "No",
        })
corr_details_df = pd.DataFrame(corr_details)

# --------------------------------------------------
# 5. HYPOTHESIS TESTING (WELCH'S T-TEST)
# --------------------------------------------------
ttest_rows = []
ttest_summary = "Hypothesis test could not be run (missing Department or Salary column)."

if dept_col and salary_col:
    top_depts = df[dept_col].value_counts().head(2).index.tolist()
    if len(top_depts) == 2:
        d1, d2 = top_depts[0], top_depts[1]
        s1 = pd.to_numeric(df.loc[df[dept_col] == d1, salary_col], errors="coerce").dropna()
        s2 = pd.to_numeric(df.loc[df[dept_col] == d2, salary_col], errors="coerce").dropna()
        t_stat, p_val = ttest_ind(s1, s2, equal_var=False)
        conclusion = (
            "Reject H0: Statistically significant difference in average salary between the two departments."
            if p_val < 0.05
            else "Fail to reject H0: No statistically significant difference in average salary."
        )
        ttest_rows.append({
            "Department_1": d1,
            "Dept_1_Mean_Salary": round(s1.mean(), 2),
            "Dept_1_Count": len(s1),
            "Department_2": d2,
            "Dept_2_Mean_Salary": round(s2.mean(), 2),
            "Dept_2_Count": len(s2),
            "Welch_t_statistic": round(t_stat, 4),
            "p_value": round(p_val, 6),
            "Alpha": 0.05,
            "Result": conclusion,
        })
        ttest_summary = (
            f"Comparing {d1} (mean = {s1.mean():,.2f}, n = {len(s1)}) vs. "
            f"{d2} (mean = {s2.mean():,.2f}, n = {len(s2)}): "
            f"t = {t_stat:.4f}, p = {p_val:.6f}. {conclusion}"
        )

ttest_df = pd.DataFrame(ttest_rows)

# --------------------------------------------------
# 6. GENERATE 6 VISUALIZATIONS
# --------------------------------------------------
saved_charts = []

# Chart 1: Age Distribution
if age_col:
    plt.figure(figsize=(8, 5))
    sns.histplot(df[age_col].dropna(), kde=True, bins=15, color="#0F6E8C")
    plt.title("Employee Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.tight_layout()
    p = CHARTS / "1_age_distribution.png"
    plt.savefig(p, dpi=150)
    plt.close()
    saved_charts.append(("Age Distribution", p))

# Chart 2: Salary Box Plot
if salary_col:
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=pd.to_numeric(df[salary_col], errors="coerce").dropna(), color="#2A9D8F")
    plt.title("Employee Salary Distribution (Box Plot)")
    plt.xlabel("Salary")
    plt.tight_layout()
    p = CHARTS / "2_salary_boxplot.png"
    plt.savefig(p, dpi=150)
    plt.close()
    saved_charts.append(("Salary Box Plot", p))

# Chart 3: Department Distribution
if dept_col:
    plt.figure(figsize=(8, 5))
    order = df[dept_col].value_counts().index
    sns.countplot(data=df, y=dept_col, order=order, color="#264653")
    plt.title("Employee Distribution by Department")
    plt.xlabel("Number of Employees")
    plt.ylabel("Department")
    plt.tight_layout()
    p = CHARTS / "3_department_distribution.png"
    plt.savefig(p, dpi=150)
    plt.close()
    saved_charts.append(("Department Distribution", p))

# Chart 4: Salary vs Performance
if salary_col and perf_col:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=perf_col, y=salary_col, color="#E76F51", alpha=0.7)
    plt.title("Salary vs Performance Rating")
    plt.xlabel("Performance Rating")
    plt.ylabel("Salary")
    plt.tight_layout()
    p = CHARTS / "4_salary_vs_performance.png"
    plt.savefig(p, dpi=150)
    plt.close()
    saved_charts.append(("Salary vs Performance", p))

# Chart 5: Performance Distribution
if perf_col:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=perf_col, color="#F4A261")
    plt.title("Performance Rating Distribution")
    plt.xlabel("Performance Rating")
    plt.ylabel("Number of Employees")
    plt.tight_layout()
    p = CHARTS / "5_performance_distribution.png"
    plt.savefig(p, dpi=150)
    plt.close()
    saved_charts.append(("Performance Rating Distribution", p))

# Chart 6: Correlation Heatmap
if len(num_cols) >= 2:
    plt.figure(figsize=(7, 5))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap (Numerical HR Variables)")
    plt.tight_layout()
    p = CHARTS / "6_correlation_heatmap.png"
    plt.savefig(p, dpi=150)
    plt.close()
    saved_charts.append(("Correlation Heatmap", p))

# --------------------------------------------------
# 7. EXPORT EXCEL WORKBOOK
# --------------------------------------------------
excel_path = OUTPUT / "hr_statistical_analysis.xlsx"
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    desc_df.to_excel(writer, sheet_name="Descriptive_Statistics", index=False)
    df.to_excel(writer, sheet_name="Analysis_Data", index=False)
    corr_matrix.to_excel(writer, sheet_name="Correlation")
    corr_details_df.to_excel(writer, sheet_name="Correlation_Details", index=False)
    if not ttest_df.empty:
        ttest_df.to_excel(writer, sheet_name="Hypothesis_Test", index=False)
    for sheet_name, col in cat_cols.items():
        if col:
            freq = df[col].value_counts(dropna=False).reset_index()
            freq.columns = [col, "Count"]
            freq["Percentage"] = (freq["Count"] / len(df) * 100).round(2)
            freq.to_excel(writer, sheet_name=sheet_name, index=False)

# --------------------------------------------------
# 8. EXPORT WORD REPORT
# --------------------------------------------------
word_path = OUTPUT / "Week2_Statistical_Analysis_Report.docx"
doc = Document()
doc.add_heading("Week 2 – Statistical Analysis & Trend Identification", level=0)
doc.add_paragraph(
    f"This report presents the descriptive and inferential statistical analysis "
    f"of the cleaned HR employee dataset ({df.shape[0]} rows, {df.shape[1]} columns)."
)

doc.add_heading("1. Descriptive Statistics", level=1)
if not desc_df.empty:
    table = doc.add_table(rows=1, cols=len(desc_df.columns))
    table.style = "Light Grid Accent 1"
    for i, col_name in enumerate(desc_df.columns):
        table.rows[0].cells[i].text = str(col_name)
    for _, row in desc_df.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)

doc.add_heading("2. Correlation Analysis (Pearson)", level=1)
if not corr_details_df.empty:
    table = doc.add_table(rows=1, cols=len(corr_details_df.columns))
    table.style = "Light Grid Accent 1"
    for i, col_name in enumerate(corr_details_df.columns):
        table.rows[0].cells[i].text = str(col_name)
    for _, row in corr_details_df.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
doc.add_paragraph(
    "Note: Correlation measures linear association and does not imply causation."
)

doc.add_heading("3. Hypothesis Testing (Welch's t-test)", level=1)
doc.add_paragraph(ttest_summary)

doc.add_heading("4. Visualizations", level=1)
for title, chart_path in saved_charts:
    doc.add_heading(title, level=2)
    doc.add_picture(str(chart_path), width=Inches(5.8))

doc.add_heading("5. Limitations & Notes", level=1)
doc.add_paragraph(
    "Results reflect the provided Week 1 cleaned dataset. Before making real-world "
    "HR policy decisions, verify data provenance and note whether the dataset is simulated."
)

doc.save(word_path)

print("\nPROJECT COMPLETED SUCCESSFULLY")
print("Excel:", excel_path)
print("Word report:", word_path)
print("Charts folder:", CHARTS)