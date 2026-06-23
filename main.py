import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("OnlineRetail.csv", encoding="latin1")

# Clean data
df = df.dropna()
df = df[df['Quantity'] > 0]

# Feature engineering
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
# -------------------------
# 1. Top 10 Countries
# -------------------------
plt.figure(figsize=(8,5))
df['Country'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 Countries by Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -------------------------
# 2. Top 10 Products
# -------------------------
plt.figure(figsize=(8,5))
df['Description'].value_counts().head(10).plot(kind='bar')
plt.title("Top 10 Selling Products")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -------------------------
# 3. Revenue by Country
# -------------------------
plt.figure(figsize=(8,5))
df.groupby('Country')['TotalPrice'].sum().sort_values(ascending=False).head(10).plot(kind='bar')
plt.title("Top Countries by Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
top_customers = df.groupby('CustomerID')['TotalPrice'].sum().sort_values(ascending=False).head(10)

print("\nTop 10 Customers by Spending:")
print(top_customers)

plt.figure(figsize=(8,5))
top_customers.plot(kind='bar')
plt.title("Top 10 Customers by Spending")
plt.xlabel("Customer ID")
plt.ylabel("Total Spending")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
customer_df = df.groupby('CustomerID')['TotalPrice'].sum().reset_index()
customer_df.columns = ['CustomerID', 'TotalSpend']

print(customer_df.head())
from sklearn.cluster import KMeans
kmeans = KMeans(n_clusters=3, random_state=42)
customer_df['Segment'] = kmeans.fit_predict(customer_df[['TotalSpend']])

print(customer_df.head())
plt.figure(figsize=(8,5))
plt.scatter(customer_df['CustomerID'], customer_df['TotalSpend'], 
            c=customer_df['Segment'])

plt.title("Customer Segmentation")
plt.xlabel("Customer ID")
plt.ylabel("Total Spending")
plt.tight_layout()
plt.show()