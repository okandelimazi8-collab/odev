import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor

from core.yardimci import veri_yukle, taban_olc, cv_olc, model_kaydet

MODUL = "sure"

PARAMETRELER = {
    "Ridge": {
        "alpha": 1.0,
        "log_hedef": False
    },
    "Ridge + log hedef": {
        "alpha": 0.5,
        "log_hedef": True
    },
    "Gradient Boosting": {
        "n_estimators": 200,
        "learning_rate": 0.045,
        "max_depth": 2,
        "min_samples_leaf": 3,
        "subsample": 0.9,
        "random_state": 42,
        "log_hedef": False
    }
}

X, y, gruplar = veri_yukle(MODUL)

sayisal = ["alan_m2", "kat_sayisi", "insaat_yili"]
kategorik = ["zemin_sinifi", "sehir"]

taban = taban_olc(MODUL, X, y, gruplar)
sonuclar = []

for ad, parametre in PARAMETRELER.items():

    ayar = parametre.copy()
    log_hedef = ayar.pop("log_hedef")

    on_isleme = ColumnTransformer([
        ("sayisal", StandardScaler(), sayisal),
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
    "Egitim araligi disindaki projelerde sure tahmini yanilabilir.",
    "Hava kosullari, tedarik gecikmeleri ve is gucu yetersizligi sonucu etkileyebilir.",
    "Model ayrintili is programi ve kritik yol analizinin yerine gecmez."
]

print("\nSecilen model:", ad)
print("R2:", cv["r2"])

model_kaydet(
    MODUL, model, X, y, cv, taban,
    ad, parametre, sinirlar
)
