# Cancer — County Level Data Analysis and Visualization

An exploratory data analysis project investigating how cancer incidence,
mortality, prevalence and five-year survival vary across 752 counties,
and how they relate to demographic, socio-economic, lifestyle and
health-system factors.

## Project Overview

- Univariate, bivariate and multivariate analysis across ten objectives
- Data cleaning and preprocessing (type correction, quality checks)
- Statistical analysis: Pearson correlation, least-squares regression,
  Kruskal–Wallis test, Spearman correlation
- Machine learning: K-Means clustering with PCA, Isolation Forest
  anomaly detection
- A composite Cancer Burden Index with weight-sensitivity testing
- Data visualization with charts for every objective

## Objectives

1. Understand the structure, quality and composition of the dataset
2. Study the distribution of cancer mortality rates across counties
3. Compare average cancer mortality rates across states
4. Identify the counties with the highest and lowest mortality rates
5. Examine the relationship between healthcare access and mortality
6. Examine how mortality varies across poverty levels
7. Investigate relationships among risk factors and cancer outcomes
8. Group counties by similar risk-factor profiles (K-Means and PCA)
9. Detect counties with unusual cancer statistics (Isolation Forest)
10. Build a composite Cancer Burden Index and test its sensitivity
    to the weights

## Dataset

`State_County_FIPS_Code_Population_M.csv` — 752 county records and
21 attributes covering demographics, socio-economic conditions,
lifestyle, health-system indicators and four cancer measures
(incidence, mortality, prevalence and five-year survival).

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- scikit-learn

## How to Run

1. Install dependencies using `pip install -r requirements.txt`.
2. Run `python clean.py` to check the data and produce
   `cleaned_data.csv`.
3. Run `python analysis.py` to execute all ten objectives. Results are
   printed to the console and charts are saved in the `outputs/` folder.

## Sustainable Development Goals

- SDG 3 — Good Health and Well-being
- SDG 1 — No Poverty
- SDG 10 — Reduced Inequalities

## Academic Project

Data Exploration and Visualization (23CS5PCDEV) — AAT Project

Department of Computer Science and Engineering

BMS College of Engineering, Bengaluru

| Name | USN |
| --- | --- |
| Ashrith K Reddy | 1BF24CS068 |
| Ayush Saha | 1BF24CS070 |
| Bhargav Patil | 1BF24CS078 |
| Chinnakotla Geethika | 1BF24CS090 |
