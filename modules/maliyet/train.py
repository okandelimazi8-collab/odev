import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

from core.yardimci import veri_yukle, taban_olc, cv_olc, model_kaydet

MODUL = "maliyet"

PARAMETRELER = {
    "Ridge": {
        "alpha": 1.0,
        "log_girdi": False,
        "log_hedef": False
    },
    "Ridge + log hedef": {
        "alpha": 0.1,
        "log_girdi": True,
        "log_hedef": True
    },
    "Gradient Boosting": {
        "n_estimators": 360,
        "learning_rate": 0.045,
        "max_depth": 3,
        "min_samples_leaf": 2,
        "subsample": 0.9,
        "random_state": 42,
        "log_girdi": False,
        "log_hedef": True
    }
}

X, y, gruplar = veri_yukle(MODUL)

sayisal = ["alan_m2", "kat_sayisi", "insaat_yili"]
kategorik = ["zemin_sinifi", "sehir"]

taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = []

for ad, parametre in PARAMETRELER.items():

    ayar = parametre.copy()
    log_girdi = ayar.pop("log_girdi")
    log_hedef = ayar.pop("log_hedef")

    if log_girdi:
        sayisal_islem = Pipeline([
            ("log", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler())
        ])
    else:
        sayisal_islem = StandardScaler()

    on_isleme = ColumnTransformer([
        ("sayisal", sayisal_islem, sayisal),
        ("kategorik", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), kategorik)
    ])

    if ad == "Gradient Boosting":
        regresor = GradientBoostingRegressor(**ayar)
    else:
        regresor = Ridge(**ayar)

    if log_hedef:
        regresor = TransformedTargetRegressor(
            regressor=regresor,
            func=np.log,
            inverse_func=np.exp
        )

    model = Pipeline([
        ("on_isleme", on_isleme),
        ("model", regresor)
    ])

    print("\nModel:", ad)
    cv = cv_olc(MODUL, model, X, y, gruplar)

    sonuclar.append((ad, model, cv, parametre))

ad, model, cv, parametre = max(
    sonuclar,
    key=lambda sonuc: sonuc[2]["r2"]
)

model.fit(X, y)

sinirlar = [
    "Egitim araligi disindaki projelerde tahmin hatasi artabilir.",
    "Enflasyon, malzeme ve iscilik fiyatlarindaki degisimler sonucu etkileyebilir.",
    "Model ayrintili metraj ve kesif hesaplarinin yerine kullanilmamalidir."
]

print("\nSecilen model:", ad)
print("R2:", cv["r2"])

model_kaydet(
    MODUL, model, X, y, cv, taban,
    ad, parametre, sinirlar
)
