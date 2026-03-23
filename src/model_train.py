from matplotlib import pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score


def train(x_train, y_train):
    clf = DecisionTreeClassifier()
    clf.fit(x_train, y_train)

    return clf

def hyperparameter_iterating(x_train, y_train):
    parameters = {
        'max_depth': [None, 4, 10, 15],
        'min_samples_split': [10, 20, 30],
        'min_samples_leaf': [15, 20, 25],
    }
    clf = DecisionTreeClassifier()
    grid = GridSearchCV(clf, parameters, n_jobs = -1, verbose = 0, cv=5, scoring='f1_weighted')
    grid.fit(x_train, y_train)
    print(grid.best_params_)

    return grid.best_estimator_


def measure_model(model, x_train, y_train, x_val, y_val, x_test, y_test):
    predictions_train = model.predict(x_train)
    predictions_val = model.predict(x_val)
    predictions_test = model.predict(x_test)

    print("Report for train:  ")
    print(classification_report(y_train, predictions_train ))
    print("Report for val:  ")
    print(classification_report(y_val, predictions_val ))
    print("Report for test:  ")
    print(classification_report(y_test, predictions_test ))


    cm = confusion_matrix(y_train, predictions_train)
    print("Confusion matrix:  ")
    print(cm)

def create_f1_to_depth_plot(x_train, y_train, x_val, y_val, x_test, y_test):
    train_scores = list()
    val_scores = list()
    test_scores = list()
    deeps = [None, 4, 10, 15]
    for deep in deeps:
        model = DecisionTreeClassifier(max_depth=deep)
        model.fit(x_train, y_train)

        train_predictions = model.predict(x_train)
        val_predictions = model.predict(x_val)
        test_predictions = model.predict(x_test)

        train_scores.append(f1_score(y_train, train_predictions, average='weighted'))
        val_scores.append(f1_score(y_val, val_predictions, average='weighted'))
        test_scores.append(f1_score(y_test, test_predictions, average='weighted'))
    plt.figure(figsize=(7, 5))
    plt.plot(deeps, train_scores, label = "train")
    plt.plot(deeps, val_scores, label = "val")
    plt.plot(deeps, test_scores, label = "test")
    plt.xlabel("Deep Tree")
    plt.ylabel("F1 Score")
    plt.legend()
    plt.grid(True)
    plt.show()