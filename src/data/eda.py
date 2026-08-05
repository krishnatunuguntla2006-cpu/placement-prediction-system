import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from src.data.load_data import load_data

# Dynamically construct output directory path: app/static/charts
BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
CHARTS_DIR = os.path.join(BASE_DIR, "app", "static", "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)


def basic_eda(df):
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nLast 5 rows:")
    print(df.tail())

    print("\nRows 25 to 35:")
    print(df.iloc[25:36])

    print("\nSample of 10 records:")
    print(df.sample(10))

    print("\nColumn names:")
    print(df.columns)

    print("\nDatatypes of features:")
    print(df.dtypes)

    print("\nComplete information:")
    df.info()

    print("\nStatistical measures:")
    print(df.describe())

    print("\nNull values per column:")
    missing = df.isnull().sum()
    print(missing)
    print("\nColumns with missing values:")
    print(missing[missing > 0])

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nTarget variable statistics:")
    print(df["PlacementStatus"].value_counts())

    # Target Distribution Plot
    count = df["PlacementStatus"].value_counts()
    plt.figure(figsize=(6, 5))
    plt.bar(count.index, count.values, color="skyblue", edgecolor="black")
    plt.title("Distribution of Placement Status")
    plt.xlabel("Placement Status")
    plt.ylabel("Count")
    plt.savefig(os.path.join(CHARTS_DIR, "placement_status_distribution.png"))
    plt.show()
    plt.close()


def univariate_eda(df):
    # 1. CGPA Histogram
    plt.figure(figsize=(6, 5))
    plt.hist(df["CGPA"], bins=10, edgecolor="black")
    plt.title("Histogram of CGPA")
    plt.xlabel("CGPA")
    plt.ylabel("Frequency")
    plt.savefig(os.path.join(CHARTS_DIR, "cgpa_histogram.png"))
    plt.show()
    plt.close()

    # 2. Gender Pie Chart
    gendercount = df["Gender"].value_counts()
    plt.figure(figsize=(6, 5))
    plt.pie(
        gendercount.values,
        labels=gendercount.index,
        autopct="%1.1f%%",
        startangle=90,
    )
    plt.title("Distribution of Gender")
    plt.savefig(os.path.join(CHARTS_DIR, "gender_distribution_pie.png"))
    plt.show()
    plt.close()

    # 3. COUNT PLOT (Countplot of Placement Status grouped by Gender)
    plt.figure(figsize=(6, 5))
    sns.countplot(x="Gender", hue="PlacementStatus", data=df, palette="Set2")
    plt.title("Placement Status by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.savefig(os.path.join(CHARTS_DIR, "countplot.png"))
    plt.show()
    plt.close()

    # 4. SCATTER PLOT (CGPA vs AptitudeTestScore colored by PlacementStatus)
    plt.figure(figsize=(6, 5))
    sns.scatterplot(
        x="CGPA",
        y="AptitudeTestScore",
        hue="PlacementStatus",
        data=df,
        alpha=0.7,
    )
    plt.title("CGPA vs Aptitude Test Score")
    plt.xlabel("CGPA")
    plt.ylabel("Aptitude Test Score")
    plt.savefig(os.path.join(CHARTS_DIR, "scatter.png"))
    plt.show()
    plt.close()

    # 5. Correlation Heatmap
    data = df[["PlacementStatus", "AptitudeTestScore", "CGPA"]].copy()
    if not pd.api.types.is_numeric_dtype(data["PlacementStatus"]):
        data["PlacementStatus"] = data["PlacementStatus"].map(
            {"Placed": 1, "Not Placed": 0}
        )

    correlation = data.corr(numeric_only=True)
    plt.figure(figsize=(6, 5))
    sns.heatmap(correlation, annot=True, cmap="Blues", fmt=".2f")
    plt.title("Correlation Matrix")
    plt.savefig(os.path.join(CHARTS_DIR, "correlation_matrix.png"))
    plt.show()
    plt.close()


if __name__ == "__main__":
    df = load_data()
    basic_eda(df)
    univariate_eda(df)