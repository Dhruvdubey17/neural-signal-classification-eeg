"""Random forest and RBF-SVM baselines over the band-power table."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config


def build_rf(n_estimators: int = 500, seed: int = config.SEED) -> Pipeline:
    """Trees split on thresholds, so no scaling step is needed here."""
    return Pipeline(
        [
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    # 320 correlated band-power columns: the sqrt feature
                    # subsample is what keeps the trees decorrelated.
                    max_features="sqrt",
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=seed,
                ),
            )
        ]
    )


def build_svm(c: float = 10.0, gamma: str | float = "scale", seed: int = config.SEED) -> Pipeline:
    """Standardisation is inside the pipeline so CV folds never see test statistics.

    The RBF kernel is a distance in the full feature space, so unscaled inputs
    would let whichever channel/band has the largest variance dominate.
    """
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("svm", SVC(C=c, gamma=gamma, kernel="rbf", probability=False, random_state=seed)),
        ]
    )


BUILDERS = {"random_forest": build_rf, "svm_rbf": build_svm}
