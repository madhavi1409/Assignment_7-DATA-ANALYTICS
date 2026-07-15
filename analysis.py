import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

plt.figure(figsize=(8,5))

avg_price.plot(kind="bar")

plt.title("Average Current Price by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Average Price (INR)")

plt.tight_layout()
plt.savefig("Q1_Average_Current_Price.png")
plt.show()

# QUESTION 2 Top 10 Most Expensive Products

top10 = (
    df.sort_values(
        "Current_Price_INR",
        ascending=False
    )
    .head(10)
)

print("\nTop 10 Most Expensive Products")
print(top10[["Model_Name","Current_Price_INR"]])

plt.figure(figsize=(10,6))

plt.barh(
    top10["Model_Name"],
    top10["Current_Price_INR"]
)

plt.title("Top 10 Most Expensive Apple Products")
plt.xlabel("Current Price (INR)")
plt.ylabel("Model")

plt.tight_layout()
plt.savefig("Q2_Top10_Expensive_Products.png")
plt.show()

# QUESTION 3 Average Discount by Platform

avg_discount = (
    df.groupby("Platform")["Discount_Pct"]
    .mean()
)

print("\nAverage Discount by Platform")
print(avg_discount)

plt.figure(figsize=(6,5))

avg_discount.plot(kind="bar")

plt.title("Average Discount by Platform")
plt.xlabel("Platform")
plt.ylabel("Average Discount (%)")

plt.tight_layout()
plt.savefig("Q3_Average_Discount.png")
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
    startangle=90
)

plt.title("Stock Status")

plt.tight_layout()
plt.savefig("Q4_Stock_Status.png")
plt.show()

# QUESTION 5 Yearly Average Product Price

df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year

yearly_price = (
    df.groupby("Year")["Current_Price_INR"]
    .mean()
)

print("\nYearly Average Price")
print(yearly_price)

plt.figure(figsize=(8,5))

plt.plot(
    yearly_price.index,
    yearly_price.values,
    marker="o"
)

plt.title("Yearly Average Product Price")
plt.xlabel("Year")
plt.ylabel("Average Price (INR)")

plt.grid(True)

plt.tight_layout()
plt.savefig("Q5_Yearly_Price_Trend.png")
plt.show()

# QUESTION 6 Average Rating by Category

avg_rating = (
    df.groupby("Product_Category")["Rating"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Rating by Category")
print(avg_rating)

plt.figure(figsize=(8,5))

avg_rating.plot(kind="bar")

plt.title("Average Rating by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Average Rating")

plt.tight_layout()
plt.savefig("Q6_Average_Rating.png")
plt.show()

# QUESTION 7 Average Discount by Sale Event

sale_discount = (
    df.groupby("Sale_Event")["Discount_Pct"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Discount by Sale Event")
print(sale_discount)

plt.figure(figsize=(8,5))

sale_discount.plot(kind="bar")

plt.title("Average Discount by Sale Event")
plt.xlabel("Sale Event")
plt.ylabel("Average Discount (%)")

plt.tight_layout()
plt.savefig("Q7_Sale_Event_Discount.png")
plt.show()

# QUESTION 8 Discount vs Rating

correlation = df["Discount_Pct"].corr(df["Rating"])

print("\nCorrelation between Discount and Rating")
print(correlation)

plt.figure(figsize=(8,5))

plt.scatter(
    df["Discount_Pct"],
    df["Rating"]
)

plt.title("Discount Percentage vs Rating")
plt.xlabel("Discount (%)")
plt.ylabel("Rating")

plt.tight_layout()
plt.savefig("Q8_Discount_vs_Rating.png")
plt.show()


# QUESTION 9 Amazon vs Flipkart Comparison

comparison = (
    df.groupby("Platform")
    .agg({
        "Current_Price_INR":"mean",
        "Discount_Pct":"mean",
        "Rating":"mean",
        "Model_Name":"count"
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

comparison.plot(
    kind="bar",
    figsize=(10,6)
)

plt.title("Amazon vs Flipkart Comparison")
plt.xlabel("Platform")
plt.ylabel("Values")

plt.tight_layout()
plt.savefig("Q9_Amazon_vs_Flipkart.png")
plt.show()

print("\nANALYSIS COMPLETED SUCCESSFULLY")
print("PNG Images Saved Successfully")