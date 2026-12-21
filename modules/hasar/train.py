import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier

from core.yardimci import veri_yukle, taban_olc, cv_olc, model_kaydet

MODUL = "hasar"

PARAMETRELER = {
    "Lojistik regresyon": {
        "tur": "logistic",
        "C": 2.0,
        "max_iter": 3000,
        "random_state": 42
    },
    "Extra Trees": {
        "tur": "extra",
        "n_estimators": 300,
        "min_samples_leaf": 1,
        "max_features": 1.0,
        "random_state": 42
    },
    "Extra Trees yaprak 3": {
        "tur": "extra",
        "n_estimators": 280,
        "min_samples_leaf": 3,
        "max_features": 1.0,
        "random_state": 42
    },
    "Gradient Boosting": {
        "tur": "gb",
        "n_estimators": 250,
        "learning_rate": 0.05,
        "max_depth": 2,
        "subsample": 0.9,
        "random_state": 42
    }
}

X, y, gruplar = veri_yukle(MODUL)

kategorik = ["yapi_turu", "deprem_bolgesi"]
sayisal = [
    sutun for sutun in X.columns
    if sutun not in kategorik
]

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = []

for ad, parametre in PARAMETRELER.items():

    ayar = parametre.copy()
    tur = ayar.pop("tur")

    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), sayisal),
        ("kategorik", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), kategorik)
    ])

    if tur == "logistic":
        siniflandirici = LogisticRegression(**ayar)
    elif tur == "extra":
        siniflandirici = ExtraTreesClassifier(**ayar)
    else:
        siniflandirici = GradientBoostingClassifier(**ayar)

    model = Pipeline([
        ("on_isleme", on_isleme),
        ("model", siniflandirici)
    ])

    print("\nModel:", ad)
    cv = cv_olc(MODUL, model, X, y, gruplar)

    sonuclar.append((ad, model, cv, parametre))

ad, model, cv, parametre = max(
    sonuclar,
    key=lambda sonuc: sonuc[2]["accuracy"]
)

model.fit(X, y)

sinirlar = [
    "Egitim verisinden farkli yapi ve deprem kosullarinda hatali siniflandirma yapabilir.",
    "Catlak ve deformasyon olcumlerindeki hatalar sonucu etkileyebilir.",
    "Model resmi hasar tespiti ve uzman muhendis incelemesinin yerine gecmez."
]

print("\nSecilen model:", ad)
print("Accuracy:", cv["accuracy"])

model_kaydet(
    MODUL, model, X, y, cv, taban,
    ad, parametre, sinirlar
)
