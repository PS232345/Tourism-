"""core.py – shared ML + recommender logic (used by app.py and the EDA notebook)."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, r2_score, mean_squared_error, mean_absolute_error)
from sklearn.metrics.pairwise import cosine_similarity

MODES = ["Business", "Couples", "Family", "Friends", "Solo"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
CLS_CAT, CLS_NUM = ["Attraction", "AttractionType", "Destination", "MonthCat"], ["VisitYear", "Rating"]
REG_CAT, REG_NUM = CLS_CAT + ["VisitMode"], ["VisitYear"]

def load(path="tourism_clean.csv"):
    d = pd.read_csv(path)
    d["MonthCat"] = d.VisitMonth.astype(str)
    return d

def _pre(cat, num):
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                              ("n", StandardScaler(), num)])

def train_classifiers(df):
    """Predict VisitMode. Returns (metrics, fitted_models, best_name, confusion_matrix, majority_baseline)."""
    X, y = df[CLS_CAT + CLS_NUM], df.VisitMode
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    zoo = {"Logistic Regression": LogisticRegression(max_iter=300, class_weight="balanced"),
           "Random Forest": RandomForestClassifier(120, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42),
           "Gradient Boosting": HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, class_weight="balanced", random_state=42)}
    fitted, rows = {}, []
    for n, m in zoo.items():
        p = Pipeline([("pre", _pre(CLS_CAT, CLS_NUM)), ("m", m)]).fit(Xtr, ytr)
        pr = p.predict(Xte); fitted[n] = p
        rows.append(dict(Model=n, Accuracy=accuracy_score(yte, pr),
                         Precision=precision_score(yte, pr, average="macro", zero_division=0),
                         Recall=recall_score(yte, pr, average="macro"), F1=f1_score(yte, pr, average="macro")))
    res = pd.DataFrame(rows); best = res.loc[res.F1.idxmax(), "Model"]
    cm = confusion_matrix(yte, fitted[best].predict(Xte), labels=MODES, normalize="true")
    return res, fitted, best, cm, float((yte == yte.mode()[0]).mean())

def train_regressors(df):
    """Predict Rating (1-5). Returns (metrics, fitted_models, best_name)."""
    X, y = df[REG_CAT + REG_NUM], df.Rating
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)
    zoo = {"Mean baseline": DummyRegressor(), "Ridge": Ridge(alpha=3),
           "Random Forest": RandomForestRegressor(100, min_samples_leaf=15, max_depth=14, n_jobs=-1, random_state=42),
           "Gradient Boosting": HistGradientBoostingRegressor(max_iter=150, learning_rate=.06, random_state=42)}
    fitted, rows = {}, []
    for n, m in zoo.items():
        p = Pipeline([("pre", _pre(REG_CAT, REG_NUM)), ("m", m)]).fit(Xtr, ytr)
        pr = np.clip(p.predict(Xte), 1, 5); fitted[n] = p
        rows.append(dict(Model=n, R2=r2_score(yte, pr), RMSE=mean_squared_error(yte, pr) ** .5, MAE=mean_absolute_error(yte, pr)))
    res = pd.DataFrame(rows)
    return res, fitted, res[res.Model != "Mean baseline"].sort_values("RMSE").Model.iloc[0]

def predict_mode_proba(clf, items, liked, month, year, rating):
    """Average the classifier's probabilities over the attractions the traveller likes (or all if none)."""
    r = items[items.AttractionId.isin(liked)] if liked else items
    X = r[["Attraction", "AttractionType", "Destination"]].copy()
    X["MonthCat"], X["VisitYear"], X["Rating"] = str(month), year, rating
    return pd.Series(clf.predict_proba(X[CLS_CAT + CLS_NUM]).mean(0), index=clf.classes_).reindex(MODES)

def predict_rating(reg, items, ids, mode, month, year):
    X = items.set_index("AttractionId").loc[ids, ["Attraction", "AttractionType", "Destination"]].copy()
    X["MonthCat"], X["VisitYear"], X["VisitMode"] = str(month), year, mode
    return np.clip(reg.predict(X[REG_CAT + REG_NUM]), 1, 5)

class Recommender:
    """Hybrid: item-item collaborative filtering + content (type/destination) + quality prior + visit-mode fit."""
    W = dict(cf=.3, content=.3, quality=.2, fit=.2)
    def __init__(self, df):
        self.items = (df.drop_duplicates("AttractionId")[["AttractionId", "Attraction", "AttractionType", "Destination"]]
                      .sort_values("AttractionId").reset_index(drop=True))
        ids = self.items.AttractionId.tolist(); self.idx = {a: i for i, a in enumerate(ids)}
        M = df.pivot_table(index="UserId", columns="AttractionId", values="Rating", aggfunc="mean").reindex(columns=ids)
        self.cf = cosine_similarity(M.sub(M.mean(axis=1), axis=0).fillna(0).values.T); np.fill_diagonal(self.cf, 0)
        self.ct = cosine_similarity(pd.get_dummies(self.items[["AttractionType", "Destination"]]).astype(float).values)
        g, s = df.Rating.mean(), df.groupby("AttractionId").Rating.agg(["mean", "count"]).reindex(ids)
        self.bayes = ((s["count"] * s["mean"] + 50 * g) / (s["count"] + 50)).values
        share = pd.crosstab(df.AttractionId, df.VisitMode, normalize="index").reindex(ids)
        self.lift = share / df.VisitMode.value_counts(normalize=True)
    @staticmethod
    def _mm(v): return (v - v.min()) / (v.max() - v.min() + 1e-9)
    def recommend(self, liked=(), types=(), mode="Couples", k=5):
        L = [self.idx[a] for a in liked]; n = len(self.items)
        cf = self.cf[:, L].mean(1) if L else np.zeros(n)
        ct = (self.ct[:, L].mean(1) if L else np.zeros(n)) + .5 * self.items.AttractionType.isin(types).values
        comp = {"cf": self._mm(cf), "content": self._mm(ct), "quality": self._mm(self.bayes), "fit": self._mm(self.lift[mode].values)}
        score = sum(self.W[c] * v for c, v in comp.items())
        why = {"cf": "Loved by travellers with similar taste", "content": "Matches the vibe you like",
               "quality": "Consistently top-rated", "fit": f"A favourite of {mode.lower()} travellers"}
        out = self.items.copy(); out["Match"] = (score * 100).round(0)
        out["Why"] = [why[max(self.W, key=lambda c: self.W[c] * comp[c][i])] for i in range(n)]
        out = out[~out.AttractionId.isin(liked)]
        return out.sort_values("Match", ascending=False).head(k).reset_index(drop=True)

def evaluate_recommender(df, k=5, seed=7):
    """Leave-one-out hit-rate@k on repeat visitors (held-out = one 4-5 star visit) vs. a popularity baseline."""
    d = df.drop_duplicates(["UserId", "AttractionId"]); rng = np.random.RandomState(seed)
    multi = d[d.UserVisits > 1]; hold = multi[multi.Rating >= 4].sample(frac=1, random_state=seed).drop_duplicates("UserId")
    rec = Recommender(d.drop(hold.index)); rest = d.drop(hold.index).groupby("UserId").AttractionId.apply(list)
    hits_h = hits_p = n = 0; pop = np.argsort(-rec.bayes)
    for _, r in hold.iterrows():
        if r.UserId not in rest.index: continue
        liked = rest[r.UserId]; n += 1
        hits_h += r.AttractionId in rec.recommend(liked, mode=r.VisitMode, k=k).AttractionId.values
        hits_p += r.AttractionId in [rec.items.AttractionId[i] for i in pop if rec.items.AttractionId[i] not in liked][:k]
    return dict(users=n, hybrid=hits_h / n, popularity=hits_p / n)

VIBE_MAP = {"Beaches": "Beach", "Historic Sites": "Museum", "History Museums": "Museum", "Speciality Museums": "Museum", "Ballets": "Museum",
            "Religious Sites": "Temple", "Ancient Ruins": "Temple", "Flea & Street Markets": "Market", "Neighborhoods": "Market",
            "Points of Interest & Landmarks": "Market", "National Parks": "Park", "Nature & Wildlife Areas": "Park", "Waterfalls": "Park",
            "Volcanos": "Park", "Caverns & Caves": "Park", "Water Parks": "Park", "Spas": "Beach"}
VIBES = ["Beach", "Museum", "Temple", "Market", "Park"]

def vibe_stats(df):
    """Expected rating + visit-mode mix per vibe, learned from the 52,930 rated visits (used to rank the unrated world catalog)."""
    d = df.assign(Vibe=df.AttractionType.map(VIBE_MAP))
    share = pd.crosstab(d.Vibe, d.VisitMode, normalize="index"); lift = share / d.VisitMode.value_counts(normalize=True)
    return d.groupby("Vibe").Rating.mean(), lift

def load_world(path="world_catalog.csv"):
    return pd.read_csv(path)
