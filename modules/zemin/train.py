import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier

from core.yardimci import veri_yukle, taban_olc, cv_olc, model_kaydet

MODUL = "zemin"

PARAMETRELER = {
    "Lojistik regresyon": {
        "tur": "logistic",
        "C": 3.0,
        "class_weight": None,
        "max_iter": 3000,
        "random_state": 42
    },
    "Dengeli lojistik regresyon": {
        "tur": "logistic",
        "C": 5.0,
        "class_weight": "balanced",
        "max_iter": 3000,
        "random_state": 42
    },
    "Extra Trees": {
        "tur": "extra",
        "n_estimators": 250,
        "min_samples_leaf": 2,
        "max_features": 1.0,
        "random_state": 42
    },
    "Gradient Boosting": {
        "tur": "gb",
        "n_estimators": 180,
        "learning_rate": 0.05,
        "max_depth": 2,
        "subsample": 0.9,
        "random_state": 42
    }
}

X, y, gruplar = veri_yukle(MODUL)

assert gruplar is not None, "Sondaj gruplari bulunamadi."

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = []

for ad, parametre in PARAMETRELER.items():

    ayar = parametre.copy()
    tur = ayar.pop("tur")

    if tur == "logistic":
        siniflandirici = LogisticRegression(**ayar)
    elif tur == "extra":
        siniflandirici = ExtraTreesClassifier(**ayar)
    else:
        siniflandirici = GradientBoostingClassifier(**ayar)

    model = Pipeline([
        ("olcekleme", StandardScaler()),
        ("model", siniflandirici)
    ])

    print("\nModel:", ad)
    cv = cv_olc(MODUL, model, X, y, gruplar)

    sonuclar.append((ad, model, cv, parametre))

def puan(sonuc):
    cv = sonuc[2]
    accuracy = cv["accuracy"]
    recall = cv["recall_pozitif"]

    if accuracy >= 0.86 and recall >= 0.80:
        seviye = 2
    elif accuracy >= 0.80 and recall >= 0.65:
        seviye = 1
    else:
        seviye = 0

    return seviye, 0.65 * accuracy + 0.35 * recall

ad, model, cv, parametre = max(sonuclar, key=puan)

model.fit(X, y)

sinirlar = [
    "Egitim verisinden farkli zemin kosullarinda tahmin guvenilirligi azalabilir.",
    "SPT olcumu, yeralti suyu ve deprem ivmesi bilgilerindeki hatalar sonucu etkileyebilir.",
    "Model gercek geoteknik tasarim ve uzman muhendis incelemesinin yerine gecmez."
]

print("\nSecilen model:", ad)
print("Accuracy:", cv["accuracy"])
print("Recall:", cv["recall_pozitif"])

model_kaydet(
    MODUL, model, X, y, cv, taban,
    ad, parametre, sinirlar
)
