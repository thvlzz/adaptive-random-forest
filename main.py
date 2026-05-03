import numpy as np
from sklearn.tree import DecisionTreeClassifier

np.random.seed(42)

N_ESTIMATORS = 30
MAX_DEPTH = 5
SUBSPACE_DIM = 2


class sample(object):
    def __init__(self, X, n_subspace, random_state=None):
        self.random_state = random_state
        self.idx_subspace = self.random_subspace(X, n_subspace)

    def __call__(self, X, y):
        idx_obj = self.bootstrap_sample(X)
        X_sampled, y_sampled = self.get_subsample(X, y, self.idx_subspace, idx_obj)
        return X_sampled, y_sampled

    def bootstrap_sample(self, X):
        rng = np.random.RandomState(self.random_state)
        n_samples = X.shape[0]
        bootstrap_indices = rng.choice(n_samples, size=n_samples, replace=True)
        unique_indices = np.unique(bootstrap_indices)
        return unique_indices

    def random_subspace(self, X, n_subspace):
        rng = np.random.RandomState(self.random_state)
        n_features = X.shape[1]
        subspace_indices = rng.choice(n_features, size=n_subspace, replace=False)
        return subspace_indices

    @staticmethod
    def get_subsample(X, y, idx_subspace, idx_obj):
        X_sampled = X[np.ix_(idx_obj, idx_subspace)]
        y_sampled = y[idx_obj]
        return X_sampled, y_sampled


class random_forest(object):
    def __init__(self, n_estimators: int, max_depth: int, subspaces_dim: int, random_state: int):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.subspaces_dim = subspaces_dim
        self.random_state = random_state
        self._estimators = []
        self.subspace_idx = []

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        for i in range(self.n_estimators):
            tree_seed = rng.randint(0, 2**31 - 1)
            sampler = sample(X, self.subspaces_dim, random_state=tree_seed)
            self.subspace_idx.append(sampler.idx_subspace)
            X_sub, y_sub = sampler(X, y)
            tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=tree_seed)
            tree.fit(X_sub, y_sub)
            self._estimators.append(tree)
        return self

    def predict(self, X):
        predictions = np.zeros((X.shape[0], self.n_estimators), dtype=int)
        for i, tree in enumerate(self._estimators):
            idx = self.subspace_idx[i]
            X_sub = X[:, idx]
            predictions[:, i] = tree.predict(X_sub)
        final_predictions = np.apply_along_axis(
            lambda row: np.bincount(row).argmax(),
            axis=1,
            arr=predictions
        )
        return final_predictions