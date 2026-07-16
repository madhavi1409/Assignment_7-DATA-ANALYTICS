import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

df = pd.read_csv("apple_products_pricing.csv")

print("Dataset Loaded Successfully")

print("\nFirst 5 Rows")
print(df.head())

print("\nLast 5 Rows")
print(df.tail())

print("\nShape")
print(df.shape)

print("\nColumns")
print(df.columns)

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Records")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("\nDataset Shape After Cleaning")
print(df.shape)


# QUESTION 1 Average Current Price by Product Category


avg_price = (
    df.groupby("Product_Category")["Current_Price_INR"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Current Price by Category")
print(avg_price)

plt.figure(figsize=(9,5))

sns.barplot(
    x=avg_price.index,
    y=avg_price.values,
    hue=avg_price.index,
    palette="Spectral",
    legend=False
)

plt.title("Average Current Price by Product Category", fontsize=14)
plt.xlabel("Product Category")
plt.ylabel("Average Price (INR)")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("Q1_Average_Current_Price.png", dpi=300)
plt.show()


# QUESTION 2 Top 10 Most Expensive Apple Products


top10 = (
    df.sort_values(
        "Current_Price_INR",
        ascending=False
    )
    .head(10)
)

print("\nTop 10 Most Expensive Products")
print(top10[["Model_Name","Current_Price_INR"]])

plt.figure(figsize=(11,6))

sns.barplot(
    data=top10,
    x="Current_Price_INR",
    y="Model_Name",
    hue="Model_Name",
    palette="viridis",
    legend=False
)

plt.title("Top 10 Most Expensive Apple Products", fontsize=14)
plt.xlabel("Current Price (INR)")
plt.ylabel("Model Name")

plt.tight_layout()
plt.savefig("Q2_Top10_Expensive_Products.png", dpi=300)
plt.show()


# QUESTION 3 Average Discount by Platform


avg_discount = (
    df.groupby("Platform")["Discount_Pct"]
    .mean()
)

print("\nAverage Discount by Platform")
print(avg_discount)

plt.figure(figsize=(6,5))

sns.barplot(
    x=avg_discount.index,
    y=avg_discount.values,
    hue=avg_discount.index,
    palette="Set2",
    legend=False
)

plt.title("Average Discount by Platform", fontsize=14)
plt.xlabel("Platform")
plt.ylabel("Average Discount (%)")

plt.tight_layout()
plt.savefig("Q3_Average_Discount.png", dpi=300)
plt.show()


# QUESTION 4 Stock Status


stock = df["Stock_Status"].value_counts()

print("\nStock Status")
print(stock)

plt.figure(figsize=(6,6))

plt.pie(
    stock,
    labels=stock.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=sns.color_palette("pastel")
)

plt.title("Stock Status", fontsize=14)

plt.tight_layout()
plt.savefig("Q4_Stock_Status.png", dpi=300)
plt.show()


# QUESTION 5 Yearly Average Product Price


df["Date"] = pd.to_datetime(df["Date"])
df["Year"] = df["Date"].dt.year

yearly_price = (
    df.groupby("Year")["Current_Price_INR"]
    .mean()
)

print("\nYearly Average Product Price")
print(yearly_price)

plt.figure(figsize=(9,5))

plt.plot(
    yearly_price.index,
    yearly_price.values,
    marker="o",
    linewidth=3,
    color="crimson"
)

plt.fill_between(
    yearly_price.index,
    yearly_price.values,
    color="crimson",
    alpha=0.3
)

plt.title("Yearly Average Product Price", fontsize=14)
plt.xlabel("Year")
plt.ylabel("Average Price (INR)")

plt.grid(True)

plt.tight_layout()
plt.savefig("Q5_Yearly_Price_Trend.png", dpi=300)
plt.show()


# QUESTION 6 Average Rating by Product Category


avg_rating = (
    df.groupby("Product_Category")["Rating"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Rating by Product Category")
print(avg_rating)

plt.figure(figsize=(9,5))

sns.barplot(
    x=avg_rating.index,
    y=avg_rating.values,
    hue=avg_rating.index,
    palette="crest",
    legend=False
)

plt.title("Average Rating by Product Category", fontsize=14)
plt.xlabel("Product Category")
plt.ylabel("Average Rating")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("Q6_Average_Rating.png", dpi=300)
plt.show()


# QUESTION 7 Average Discount by Sale Event


sale_discount = (
    df.groupby("Sale_Event")["Discount_Pct"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Discount by Sale Event")
print(sale_discount)

plt.figure(figsize=(9,5))

sns.barplot(
    x=sale_discount.index,
    y=sale_discount.values,
    hue=sale_discount.index,
    palette="rocket",
    legend=False
)

plt.title("Average Discount by Sale Event", fontsize=14)
plt.xlabel("Sale Event")
plt.ylabel("Average Discount (%)")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig("Q7_Sale_Event_Discount.png", dpi=300)
plt.show()


# QUESTION 8 Discount vs Rating


correlation = df["Discount_Pct"].corr(df["Rating"])

print("\nCorrelation between Discount and Rating")
print(correlation)

plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="Discount_Pct",
    y="Rating",
    hue="Platform",
    palette="Set1",
    s=90
)

plt.title("Discount Percentage vs Customer Rating", fontsize=14)
plt.xlabel("Discount Percentage (%)")
plt.ylabel("Customer Rating")

plt.tight_layout()
plt.savefig("Q8_Discount_vs_Rating.png", dpi=300)
plt.show()


# QUESTION 9 Amazon vs Flipkart Comparison


comparison = (
    df.groupby("Platform")
    .agg({
        "Current_Price_INR": "mean",
        "Discount_Pct": "mean",
        "Rating": "mean",
        "Model_Name": "count"
    })
)

comparison.columns = [
    "Average Price",
    "Average Discount",
    "Average Rating",
    "Total Products"
]

print("\nAmazon vs Flipkart Comparison")
print(comparison)

ax = comparison.plot(
    kind="bar",
    figsize=(10,6),
    colormap="viridis"
)

plt.title("Amazon vs Flipkart Comparison", fontsize=14)
plt.xlabel("Platform")
plt.ylabel("Values")
plt.xticks(rotation=0)

# Value labels
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=8)

plt.tight_layout()
plt.savefig("Q9_Amazon_vs_Flipkart.png", dpi=300)
plt.show()

print("ANALYSIS COMPLETED SUCCESSFULLY")
print("All PNG Images Saved Successfully")
