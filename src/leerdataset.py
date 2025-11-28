import pandas as pd
df= pd.read_csv('diabetes_dataset.csv')
print(df.head())
print(df.describe())
print(df.info())
print("--- Conteo de valores en la columna 'gender' ---")
print(df['gender'].value_counts())
print("\n")

print("--- Conteo de valores en la columna 'diabetes_stage' ---")
print(df['diabetes_stage'].value_counts())
print("\n")

print("--- Distribución porcentual en 'diabetes_stage' ---")
print(df['diabetes_stage'].value_counts(normalize=True))
import matplotlib.pyplot as plt
import seaborn as sns
