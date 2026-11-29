"""Load the GA2 XGBoost model and turn a user's description of a collision into a risk group and an explanation.

The model is stored as plain XGBoost JSON plus the list of columns it was trained on. tree_engine.py reads the trees
directly, so the app needs neither scikit-learn nor the xgboost package (which needs libomp on a Mac). Kept apart from app.py so it can be tested without Streamlit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tree_engine import Booster

HERE = Path(__file__).parent

TIME_BANDS = [(0, 5, "Night 00-05"), (6, 9, "AM peak 06-09"), (10, 15, "Daytime 10-15"),
              (16, 19, "PM peak 16-19"), (20, 23, "Evening 20-23")]


def time_band(hour):
    for lo, hi, name in TIME_BANDS:
        if lo <= hour <= hi:
            return name
    raise ValueError(hour)


class RiskModel:
    def __init__(self, folder=HERE):
        folder = Path(folder)
        self.booster = Booster(folder / "xgb_model.json")
        self.meta = json.load(open(folder / "app_meta.json"))
        self.cat, self.num = self.meta["cat"], self.meta["num"]
        self.columns = self.meta["columns"]
        self.index = {c: i for i, c in enumerate(self.columns)}
        self.groups = [self._original(c) for c in self.columns]
        self.edges = np.array(self.meta["decile_edges"])

    def _original(self, column):
        name = column.split("__", 1)[1]
        for c in sorted(self.cat, key=len, reverse=True):
            if name.startswith(c + "_"):
                return c
        return name

    def build_row(self, inp):
        """inp holds what the user chose; everything else gets the most common 2025 value."""
        row = dict(self.meta["defaults"])
        row.update({k: v for k, v in inp.items() if k in row})
        row["time_band"] = time_band(int(row["hour"]))
        row["is_weekend"] = int(row["day_of_week"] in ("Sat", "Sun"))
        row["is_dark"] = int(str(row["light_conditions"]).startswith("Dark"))
        row["multi_vehicle"] = int(row["number_of_vehicles"] >= 2)
        row["young_driver"] = int(row["driver_age_band"] == "Under 25")
        row["older_driver"] = int(row["driver_age_band"] == "70+" or inp.get("older_driver", 0) == 1)
        if row["junction_detail"] == "Not at junction":
            row["junction_control"] = "Not applicable"
            row["second_road_class"] = "Not applicable"
        for c in self.cat:
            row[c] = str(row[c])
        for c in self.num:
            row[c] = float(row[c])
        return row

    def encode(self, row):
        """Same one-hot layout as the training pipeline: rare categories share one 'infrequent' column,
        unseen ones get all zeros, numeric columns pass through."""
        x = [0.0] * len(self.columns)
        for c in self.cat:
            v = row[c]
            key = f"c__{c}_{v}"
            if v in self.meta["infrequent"].get(c, []):
                key = f"c__{c}_infrequent_sklearn"
            if key in self.index:
                x[self.index[key]] = 1.0
        for c in self.num:
            x[self.index[f"n__{c}"]] = float(np.float32(row[c]))
        return x   # 0 means "missing", as in the sparse training matrix (handled in tree_engine)

    def predict(self, row):
        score = self.booster.predict(self.encode(row))
        group = int(np.searchsorted(self.edges, score, side="right")) + 1
        return {"score": score, "group": group,
                "group_ksi": self.meta["decile_ksi"][group - 1],
                "flagged": score >= self.meta["threshold"]}

    def explain(self, row):
        """Exact XGBoost SHAP contributions, one-hot columns added back to their original feature."""
        contrib = self.booster.contribs(self.encode(row))
        s = pd.Series(contrib[:-1]).groupby(self.groups).sum()
        return s.reindex(s.abs().sort_values(ascending=False).index), float(contrib[-1])

    def label(self, feature):
        extra = {"has_bus": "Bus involved", "has_van": "Van involved", "has_hgv": "Lorry (HGV) involved",
                 "young_driver": "Driver under 25", "month": "Month", "is_weekend": "Weekend", "is_dark": "Dark",
                 "multi_vehicle": "Two or more vehicles", "time_band": "Time of day", "day_of_week": "Day of week",
                 "first_road_class": "Road class", "road_surface_conditions": "Road surface"}
        return self.meta["labels"].get(feature, extra.get(feature, feature.replace("_", " ").capitalize()))

    def describe(self, feature, row):
        """Label with the value used, e.g. 'Car involved: no' or 'Speed limit: 60 mph'."""
        v, name = row[feature], self.label(feature)
        if feature == "speed_limit":
            return f"{name}: {int(v)} mph"
        if feature in ("number_of_vehicles", "hour", "month"):
            return f"{name}: {int(v)}"
        if feature in self.num:
            return f"{name}: {'yes' if int(v) == 1 else 'no'}"
        return f"{name}: {v}"
