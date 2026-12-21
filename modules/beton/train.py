import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from core.yardimci import veri_yukle, taban_olc, cv_olc, model_kaydet

MODUL = "beton"

X, y, gruplar = veri_yukle(MODUL)
taban = taban_olc(MODUL, X, y, gruplar)

adaylar = {
    "Ridge": Ridge(alpha=1.0),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=420,
        learning_rate=0.045,
        max_depth=3,
        min_samples_leaf=2,
        subsample=0.9,
        random_state=42
    ),

    "Gradient Boosting derinlik 2": GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=2,
        subsample=0.9,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=350,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=42
    )
}

sonuclar = []

for ad, algoritma in adaylar.items():
    model = Pipeline([
        ("olcekleme", StandardScaler()),
        ("model", algoritma)
    ])

    print("\nModel:", ad)
    cv = cv_olc(MODUL, model, X, y, gruplar)
    sonuclar.append((ad, model, cv, algoritma.get_params()))

ad, model, cv, parametreler = max(
    sonuclar, key=lambda s: s[2]["r2"]
)

model.fit(X, y)

sinirlar = [
    "Egitim verisi disindaki karisimlarda tahmin hatasi artabilir.",
    "Kur sicakligi ve agrega niteligindeki farklar sonucu etkileyebilir.",
    "Model laboratuvar basinç deneylerinin yerine gecmez."
]

print("\nSecilen model:", ad)
print("R2:", cv["r2"])

model_kaydet(
    MODUL, model, X, y, cv, taban,
    ad, parametreler, sinirlar
)
