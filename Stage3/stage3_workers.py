import time
from sklearn.ensemble import RandomForestClassifier


def start_worker(X_, y_, folds_, seed_, ready):
    """Keep a private copy of the data, then wait until all workers are ready."""
    global X, y, folds, seed
    X, y, folds, seed = X_, y_, folds_, seed_
    ready.wait()


def run_task(task):
    """Train and test one forest. Return its accuracy and the time it took."""
    settings, fold = task
    train, test = folds[fold]
    start = time.perf_counter()
    model = RandomForestClassifier(**settings, random_state=seed, n_jobs=1)     # n_jobs=1: one core per worker
    model.fit(X[train], y[train])
    accuracy = model.score(X[test], y[test])
    return accuracy, time.perf_counter() - start


def run_all_tasks(tasks):
    """Sequential version: one task after another."""
    return [run_task(task) for task in tasks]
