import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV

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

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train, y_train)
predikcija_dummy = dummy.predict(X_test)
print("Dummy tacnost:", accuracy_score(y_test, predikcija_dummy))

stablo = DecisionTreeClassifier(random_state=42)
stablo.fit(X_train, y_train)
predikcija_stablo = stablo.predict(X_test)
print("Decision Tree tacnost:", accuracy_score(y_test, predikcija_stablo))

suma = RandomForestClassifier(n_estimators=100, random_state=42)
suma.fit(X_train, y_train)
predikcija_suma = suma.predict(X_test)
print("Random Forest tacnost:", accuracy_score(y_test, predikcija_suma))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
predikcija_knn = knn.predict(X_test_scaled)
print("KNN tacnost:", accuracy_score(y_test, predikcija_knn))

print("\nDummy:")
print(classification_report(y_test, predikcija_dummy, zero_division=0))

print("\nDecision Tree:")
print(classification_report(y_test, predikcija_stablo, zero_division=0))

print("\nRandom Forest:")
print(classification_report(y_test, predikcija_suma, zero_division=0))

print("\nKNN:")
print(classification_report(y_test, predikcija_knn, zero_division=0))

velicine = ["XXS", "S", "M", "L", "XL", "XXL", "XXXL"]

def prikazi_matricu(predikcija, naziv):
    ConfusionMatrixDisplay.from_predictions(
        y_test, predikcija, labels=velicine, cmap="Blues"
    )
    plt.title(naziv)
    plt.xlabel("Predvidjena velicina")
    plt.ylabel("Stvarna velicina")
    plt.show()


prikazi_matricu(predikcija_dummy, "Dummy")
prikazi_matricu(predikcija_stablo, "Decision Tree")
prikazi_matricu(predikcija_suma, "Random Forest")
prikazi_matricu(predikcija_knn, "KNN")

grupe_train = grupe.iloc[trening]
validacija = GroupKFold(n_splits=5)

def proveri_model(model, naziv):
    rezultati = cross_val_score(
        model, X_train, y_train,
        cv=validacija, groups=grupe_train
    )
    print(naziv, "prosecna tacnost:", rezultati.mean())


proveri_model(dummy, "Dummy")
proveri_model(stablo, "Decision Tree")
proveri_model(suma, "Random Forest")
proveri_model(make_pipeline(StandardScaler(), knn), "KNN")

parametri = {
    "n_estimators": [50, 100],
    "max_depth": [10, 20, None]
}

pretraga = GridSearchCV(suma, parametri, cv=validacija, scoring="accuracy")

pretraga.fit(X_train, y_train, groups=grupe_train)

print("Najbolji parametri:", pretraga.best_params_)
print("Najbolja prosecna tacnost:", pretraga.best_score_)

najbolji_model = pretraga.best_estimator_
predikcija_najbolji = najbolji_model.predict(X_test)

print("Tacnost nakon optimizacije:", accuracy_score(y_test, predikcija_najbolji))

joblib.dump(najbolji_model, "model.pkl")

print("Model je uspesno sacuvan.")