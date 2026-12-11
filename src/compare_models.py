from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


def fit_compare_models(x_train_scaled):
    iso = IsolationForest(n_estimators=200, contamination=0.005, random_state=42, n_jobs=-1)
    iso.fit(x_train_scaled)
    svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.005)
    svm.fit(x_train_scaled)
    return iso, svm


def compare_scores(models, x_test_scaled):
    iso, svm = models
    iso_scores = -iso.score_samples(x_test_scaled)
    svm_scores = -svm.score_samples(x_test_scaled)
    iso_predictions = (iso.predict(x_test_scaled) == -1).astype(int)
    svm_predictions = (svm.predict(x_test_scaled) == -1).astype(int)
    return iso_scores, iso_predictions, svm_scores, svm_predictions
