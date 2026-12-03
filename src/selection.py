"""Walk-forward model selection shared by the experiment runners."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from .config import CV_SPLITS


def walk_forward_select(builder, grid, X, y):
    """Return the parameters with the highest mean AUC over five purged folds."""
    folds = TimeSeriesSplit(n_splits=CV_SPLITS, gap=1)
    best = (None, -np.inf)
    for params in grid:
        aucs = []
        for train, valid in folds.split(X):
            model = builder(**params).fit(X.iloc[train], y.iloc[train])
            proba = model.predict_proba(X.iloc[valid])[:, 1]
            aucs.append(roc_auc_score(y.iloc[valid], proba))
        mean_auc = float(np.mean(aucs))
        if mean_auc > best[1]:
            best = (params, mean_auc)
    return best
