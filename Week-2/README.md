# Week 2 – Statistical Analysis & Trend Identification

## Project Overview
This project performs descriptive and inferential statistical analysis on the cleaned HR employee dataset prepared in Week 1 (`120` rows × `12` columns, including `Age`, `Gender`, `Department`, `Job_Title`, `Date_of_Joining`, `Employment_Status`, `Annual_Salary_INR`, `Performance_Rating`, and `Work_Location`)[cite: 7].

## Objectives
- Compute descriptive statistics (mean, median, mode, variance, standard deviation, quartiles, IQR, min, and max) for key numerical HR variables.
- Summarize workforce distributions across categorical dimensions (departments, gender, employment status, and work location).
- Generate statistical visualizations to inspect distributions, spread, outliers, and relationships.
- Evaluate linear relationships using Pearson correlation and compare department salaries using Welch's independent samples t-test.

## Project Structure
- `data/hr_employee_cleaned.csv`: Cleaned HR employee dataset from Week 1[cite: 7]
- `hr_statistical_analysis.py`: End-to-end Python analysis, charting, Excel, and Word report generator[cite: 5, 7]
- `visualizations/`: Generated PNG charts (distributions, box plot, scatter plot, and correlation heatmap)[cite: 7]
- `output/hr_statistical_analysis.xlsx`: Multi-sheet Excel workbook with statistical summaries and hypothesis test results[cite: 7]
- `output/Week2_Statistical_Analysis_Report.docx`: Formatted Word report with tables, embedded charts, and findings[cite: 7]
- `Portal_Submission_Description.txt`: Internship portal submission narrative (200+ words)[cite: 5, 7]

## Setup & Execution
1. Install dependencies:
   ```bash
   python -m pip install pandas numpy matplotlib seaborn scipy openpyxl python-docx
   ```[cite: 7]
2. Run the analysis script from the Week 2 folder:
   ```bash
   python hr_statistical_analysis.py
   ```[cite: 7]
3. Review the generated files inside `visualizations/` and `output/`[cite: 7].

## Statistical Methods & Notes
- **Descriptive & Frequency Analysis:** Central tendency, dispersion, and category counts/percentages.
- **Inferential Analysis:** Pearson correlation (linear association only; does not imply causation) and Welch's t-test (α = 0.05) across the two largest departments.
- **Dataset Disclosure:** Synthetic/simulated placeholder records (e.g., `employee1@example.com`) are used for internship demonstration purposes and should not drive real-world HR policy decisions without source verification[cite: 7].