# AI-Job-Recommender-System
# Job Market Analysis & Recommender System


##  Project Overview

This project provides a comprehensive **Exploratory Data Analysis (EDA)** of the modern job market, focusing specifically on **data-related roles** (Data Scientists, Engineers, Analysts, etc.). Using a massive, current dataset of LinkedIn job postings, the analysis is designed to identify and visualize key market trends, and the project lays the groundwork for a **Content-Based Job Recommender System**.

### Key Goals:
* **Data Cleaning & Normalization:** Process over a million unstructured job titles, company names, and locations.
* **In-Depth Market Analysis (EDA):** Analyze global job demand using **percentage-based** metrics to accurately compare demand across countries of vastly different sizes (correcting for the US data skew).
* **Job Demand Trends:** Identify the most in-demand data roles, top hiring industries, and most active companies.
* **Recommender Foundation:** Prepare structured, cleaned data suitable for building a model that suggests jobs based on job description content and required skills.

---

##  Data Source

The analysis is powered by a large public dataset of LinkedIn job postings, providing deep insights into global hiring practices.

| Detail | Value |
| :--- | :--- |
| **Dataset Name** | **1.3M+ LinkedIn Jobs and Skills (2024)** |
| **Source** | [Kaggle](https://www.kaggle.com/datasets/asaniczka/1-3m-linkedin-jobs-and-skills-2024?resource=download) |

---

##  Technology Stack

This project is built using the standard Python data science ecosystem, relying on efficient in-memory processing.

### Core Libraries
* **Python:** Primary language.
* **Pandas & NumPy:** Core tools for data loading, manipulation, and cleaning (`data_cleaning.ipynb`, `EDA.ipynb`).
* **Plotly Express:** Used for creating interactive, normalized visualizations (e.g., stacked bar charts showing percentage composition).
* **Seaborn & Matplotlib:** Used for standard statistical charting.
* **`re` (Regular Expressions):** Critically used for **Job Title Normalization** and categorization (e.g., transforming dozens of raw titles into 12 standardized data roles).
* **NLTK (Natural Language Toolkit):** Used for text processing (tokenization, stop word removal) of job descriptions and skills.

##  Key Findings from Analysis

The EDA was restructured to prioritize **relative demand** over absolute volume.

* **Necessity of Normalization:** Due to the overwhelming volume of data from the United States (over 90% of the sample), analysis based on raw counts was misleading. All comparative charts use percentages (e.g., "Data Scientist as a percentage of all data jobs in Canada").
* **Job Title Standardization:** The use of regular expressions was highly effective in standardizing hundreds of variations of job postings into 12 distinct, clean categories, allowing for accurate demand comparison.
* **Industry Demand:** Analysis reveals which specific data roles are driving demand within top hiring industries like Tech, Finance, and Consulting.

