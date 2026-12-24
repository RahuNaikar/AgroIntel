"""Create the simulated datasets and train the models.

Run from anywhere:  python models/train_models.py
"""

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.training import make_crop_data, make_yield_data, train_all  # noqa: E402


def main():
    crop_df, yield_df = make_crop_data(), make_yield_data()
    crop_df.to_csv(ROOT / "data" / "crop_data.csv", index=False)
    yield_df.to_csv(ROOT / "data" / "yield_data.csv", index=False)
    bundle = train_all(crop_df, yield_df)
    joblib.dump(bundle, ROOT / "models" / "agrointel_models.joblib", compress=3)
    (ROOT / "models" / "metrics.json").write_text(json.dumps(bundle["metrics"], indent=2), encoding="utf-8")
    c, y = bundle["metrics"]["crop"], bundle["metrics"]["yield"]
    print(f"Crop model : accuracy {c['accuracy']:.1%}, top-3 {c['top3_accuracy']:.1%}, "
          f"5-fold {c['cv_mean']:.1%} ± {c['cv_std']:.1%}")
    print(f"Yield model: R² {y['r2']:.3f}, 10–90% range covers {y['range_coverage']:.0%} of test rows")


if __name__ == "__main__":
    main()
