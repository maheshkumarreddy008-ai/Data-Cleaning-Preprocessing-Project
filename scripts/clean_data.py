import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

# Load dataset
file_path = "data/raw/customers-100.csv"
df = pd.read_csv(file_path)

# Display first rows
print(df.head())

# Check dataset info
print(df.info())

# Check missing values
print(df.isnull().sum())

# Remove duplicates
df = df.drop_duplicates()

# Standardize column names
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# Numerical columns
num_cols = df.select_dtypes(include=np.number).columns

if len(num_cols) > 0:
    num_imputer = SimpleImputer(strategy="median")
    df[num_cols] = num_imputer.fit_transform(df[num_cols])

# Categorical columns
cat_cols = df.select_dtypes(include="object").columns

if len(cat_cols) > 0:
    cat_imputer = SimpleImputer(strategy="most_frequent")
    df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

# Standardize text
for col in cat_cols:
    df[col] = df[col].astype(str).str.lower().str.strip()

# Save cleaned file
output_path = "data/cleaned/cleaned_customers.csv"
df.to_csv(output_path, index=False)

print("Cleaning completed!")