import ast

import numpy as np
from sklearn.base import clone
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import SEED
from src.evaluate import choose_threshold

# fixed MLP settings, as in lecture: sigmoid hidden units, softmax output with cross-entropy loss,
# backprop + mini-batch gradient descent with momentum. sklearn's alpha is the L2 penalty (lambda).
MLP_FIXED = {"activation": "logistic", "solver": "sgd", "learning_rate_init": 0.05, "momentum": 0.9,
             "nesterovs_momentum": False, "batch_size": 32, "max_iter": 1000, "random_state": SEED}


def pipeline_and_grid(model_name):
    # the model and hyperparameter grid searched by nested CV (05_run_models.py)
    # StandardScaler = z-score feature normalization (zero mean, unit std), fit on training folds only
    if model_name == "svm":
        # soft-margin SVM; SVC does one-vs-one voting (24 classes -> 276 binary SVMs)
        # RBF kernel exp(-||u - u'||^2 / (2 sigma^2)) -> sklearn gamma = 1 / (2 sigma^2)
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", SVC())])
        grid = [
            {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 100, 1000],
             "clf__gamma": [0.001, 0.003, 0.01, 0.03, 0.1]},
            {"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1, 10, 100]},
        ]
    else:
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", MLPClassifier(**MLP_FIXED))])
        grid = {"clf__hidden_layer_sizes": [(16,), (32,), (64,), (128,), (64, 32)],
                "clf__alpha": [1e-4, 1e-3, 1e-2, 1e-1]}
    return pipe, grid


def read_value(text):
    # saved settings are strings: "100" -> 100, "(16,)" -> (16,), "rbf" stays "rbf"
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def build_model(model_name, params):
    # rebuild a pipeline from saved best params, e.g. {"clf__C": "100", "clf__gamma": "0.01"}
    pipe, _ = pipeline_and_grid(model_name)
    return pipe.set_params(**{k: read_value(v) for k, v in params.items()})


def fallback_threshold(model, X, y, groups, X_unknown, groups_unknown):
    # "not recognized" threshold from training players only: refit the chosen model leaving out
    # one player at a time, collect confidences on that player's known and unknown chords
    conf_known, correct_known, conf_unknown = [], [], []
    for p in np.unique(groups):
        fit = groups != p
        m = clone(model).fit(X[fit], y[fit])
        proba = m.predict_proba(X[~fit])
        conf_known.append(proba.max(axis=1))
        correct_known.append(m.classes_[proba.argmax(axis=1)] == y[~fit])
        conf_unknown.append(m.predict_proba(X_unknown[groups_unknown == p]).max(axis=1))
    return choose_threshold(np.concatenate(conf_known), np.concatenate(correct_known), np.concatenate(conf_unknown))
