"""XGBoost needs integer labels; this wrapper keeps the class names like the other models."""
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


class NamedXGBClassifier:
    def __init__(self, **params):
        self.params = params

    def fit(self, X, y):
        self.encoder = LabelEncoder()
        self.model = XGBClassifier(random_state=42, n_jobs=-1, tree_method="hist", **self.params)
        self.model.fit(X, self.encoder.fit_transform(y))
        self.classes_ = self.encoder.classes_
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    # Store the booster in XGBoost's portable JSON format instead of its raw memory snapshot.
    def __getstate__(self):
        state = self.__dict__.copy()
        state["model"] = bytes(self.model.get_booster().save_raw("json"))
        return state

    def __setstate__(self, state):
        raw = state.pop("model")
        self.__dict__.update(state)
        self.model = XGBClassifier()
        self.model.load_model(bytearray(raw))
