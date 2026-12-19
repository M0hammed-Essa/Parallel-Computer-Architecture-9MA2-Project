"""Worker code for ARTI 503 Assignment 2 (must live in a module so it works with 'spawn' on Windows)."""
from sklearn.ensemble import RandomForestClassifier

G = {}          # per-process globals, filled by init_worker


def init_worker(X, y, folds, keys, combos, seed, rounds, mode, shared):
    G.update(X=X, y=y, folds=folds, keys=keys, combos=combos,
             seed=seed, rounds=rounds, mode=mode, shared=shared)


def warm_up(_):
    return 0


def run_task(tid):
    """One task = fit + score one (combo, fold). Then update the shared state according to G['mode']."""
    X, y, folds = G["X"], G["y"], G["folds"]
    combo_idx, fold_idx = divmod(tid, len(folds))
    params = dict(zip(G["keys"], G["combos"][combo_idx]))
    tr, va = folds[fold_idx]

    model = RandomForestClassifier(random_state=G["seed"], n_jobs=1, **params)
    model.fit(X[tr], y[tr])
    flags = (model.predict(X[va]) == y[va]).tolist()      # True where the prediction is correct
    acc = sum(flags) / len(flags)

    mode, S, rounds = G["mode"], G["shared"], G["rounds"]
    local = 0

    if mode == "race":                                     # NO synchronisation (unsafe)
        tally, done = S["tally"], S["done"]
        best_score, best_idx = S["best_score"], S["best_idx"]
        for _ in range(rounds):
            for ok in flags:
                if ok:
                    tally.value += 1                       # >>> RACE 1: lost updates (read-modify-write)
        done.value += 1                                    # >>> RACE 2: lost updates
        if acc > best_score.value:                         # >>> RACE 3: check ...
            best_score.value = acc                         # ... then act, two separate writes
            best_idx.value = tid

    elif mode == "lock":                                   # one global lock = critical section
        lock = S["lock"]
        tally, done = S["tally"], S["done"]
        best_score, best_idx = S["best_score"], S["best_idx"]
        for _ in range(rounds):
            for ok in flags:
                if ok:
                    with lock:                             # critical section 1
                        tally.value += 1
        with lock:                                         # critical section 2
            done.value += 1
        with lock:                                         # critical section 3 (check-then-act kept whole)
            if acc > best_score.value:
                best_score.value = acc
                best_idx.value = tid

    elif mode == "atomic":                                 # one lock PER variable (closest Python gets to atomics)
        tally, done = S["tally"], S["done"]                # multiprocessing.Value objects carry their own lock
        best_score, best_idx, best_lock = S["best_score"], S["best_idx"], S["best_lock"]
        for _ in range(rounds):
            for ok in flags:
                if ok:
                    with tally.get_lock():
                        tally.value += 1
        with done.get_lock():
            done.value += 1
        with best_lock:
            if acc > best_score.value:
                best_score.value = acc
                best_idx.value = tid

    elif mode == "reduction":                              # NO shared state: private partial result, merged by parent
        for _ in range(rounds):
            for ok in flags:
                if ok:
                    local += 1

    return tid, acc, local
