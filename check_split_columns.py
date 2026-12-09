import pandas as pd

file_path = r"D:\Deepfake_Research\dataset_split.csv"

data = pd.read_csv(file_path)

print("Column names:")
print(data.columns)

print("\nFirst 5 rows:")
print(data.head())