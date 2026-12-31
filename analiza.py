import pandas as pd
import matplotlib.pyplot as plt

podaci = pd.read_csv("data/final_test.csv")

print("Prvih 5 redova:")
print(podaci.head())

print("\nBroj redova:", len(podaci))

print("\nBroj praznih polja po kolonama:")
print(podaci.isnull().sum())

print("\nOsnovna statistika:")
print(podaci.describe().round(2))

podaci = podaci.dropna()
podaci = podaci[(podaci["age"] >= 18) & (podaci["age"] <= 100)]

print("\nBroj redova nakon ciscenja:", len(podaci))

print("\nBroj ponovljenih redova:", podaci.duplicated().sum())

print("\nBroj primera za svaku velicinu:")
print(podaci["size"].value_counts())

velicine = ["XXS", "S", "M", "L", "XL", "XXL", "XXXL"]

broj_velicina = podaci["size"].value_counts().reindex(velicine)

plt.bar(velicine, broj_velicina, color="skyblue")
plt.title("Raspodela velicina odece")
plt.xlabel("Velicina")
plt.ylabel("Broj primera")
plt.show()

prosecna_tezina = podaci.groupby("size")["weight"].mean().reindex(velicine)

plt.bar(velicine, prosecna_tezina, color="lightgreen")
plt.title("Prosecna tezina po velicini odece")
plt.xlabel("Velicina")
plt.ylabel("Prosecna tezina (kg)")
plt.show()