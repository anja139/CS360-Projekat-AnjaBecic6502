import pandas as pd

podaci = pd.read_csv("data/final_test.csv")

print("Prvih 5 redova:")
print(podaci.head())

print("\nBroj redova:", len(podaci))
print("Broj kolona:", len(podaci.columns))

print("\nBroj praznih polja po kolonama:")
print(podaci.isnull().sum())

print("\nBroj ponovljenih redova:", podaci.duplicated().sum())

print("\nBroj primera za svaku velicinu:")
print(podaci["size"].value_counts())

print("\nOsnovna statistika:")
print(podaci.describe().round(2))