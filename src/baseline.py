import numpy as np
from sklearn.metrics import classification_report

def baseline(x_val, y_val):
    score = (0.4 * x_val['log_reviews'] + 0.5 * x_val['log_favourites'])
    first = score.quantile(0.33)
    second = score.quantile(0.66)
    predictions = np.where(score <= first, "Неизвестный",
                           np.where(score >= second, "Популярный", "Средне популярный" ))
    return classification_report(y_val, predictions, zero_division=0)