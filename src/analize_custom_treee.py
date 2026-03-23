from sklearn.model_selection import GridSearchCV

from src.tree.TreeImpl import TreeImpl

def custom_hyperparameter_iterating(x_train, y_train):
    parameters = {
        'min_split': [10, 15, 20, 30],
        'min_leaf': [10, 20, 25, 30],
    }
    clf = TreeImpl()
    grid = GridSearchCV(clf, parameters, n_jobs = -1, verbose = 0, cv=5, scoring='f1_weighted')
    grid.fit(x_train, y_train)
    print(grid.best_params_)

    return grid.best_estimator_
