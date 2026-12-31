import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

podaci = pd.read_csv("data/final_test.csv")

podaci = podaci.dropna()
podaci = podaci[(podaci["age"] >= 18) & (podaci["age"] <= 100)]

X = podaci[["weight", "age", "height"]]
y = podaci["size"]

grupe = podaci.groupby(["weight", "age", "height"]).ngroup()

podela = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

for trening, test in podela.split(X, y, grupe):
    X_train = X.iloc[trening]
    X_test = X.iloc[test]
    y_train = y.iloc[trening]
    y_test = y.iloc[test]

print("Broj primera za treniranje:", len(X_train))
print("Broj primera za testiranje:", len(X_test))