from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score

from src.tree.TreeNode import TreeNode

class TreeImpl:
    def __init__(self, min_split = 2, min_leaf = 1):
        self.min_split = min_split
        self.min_leaf = min_leaf
        self.root = None

    def count_gini(self, y):
        counts = Counter(y)
        gini = 1
        if len(y) == 0:
            return 0
        for c in counts.values():
            gini -= (c / len(y)) **2

        return gini

    def split_idxs(self, x, f_idx, threshold):
        left_idx = []
        right_idx = []
        for i in range(len(x)):
            if x[i, f_idx] <= threshold:
                left_idx.append(i)
            else:
                right_idx.append(i)
        return left_idx, right_idx

    def count_children_gini(self, y, left_idxs, right_idxs):
        l_gini = self.count_gini([y[j] for j in left_idxs])
        r_gini = self.count_gini([y[j] for j in right_idxs])

        gini_dependend = len(left_idxs) / len(y) * l_gini + len(right_idxs) / len(y) * r_gini
        return gini_dependend

    def find_best_split(self, x, y):
        best_feature = None
        best_threshold = None
        best_gain = -1

        p_gini = self.count_gini(y)

        for f_idx in range(x.shape[1]):
            thresholds = np.unique(x[:, f_idx])
            for threshold in thresholds:
                left_idxs, right_idxs = self.split_idxs(x, f_idx, threshold)

                if len(left_idxs) < self.min_leaf or len(right_idxs) < self.min_leaf:
                    continue

                profit = p_gini - self.count_children_gini(y, left_idxs, right_idxs)
                if profit > best_gain:
                    best_gain, best_threshold, best_feature = profit, threshold, f_idx

        return best_feature, best_threshold

    def create_leaf_node(self, y):
        counts = Counter(y)
        most_common = None
        max_count = -1

        for c in counts:
            if counts[c] > max_count:
                max_count = counts[c]
                most_common = c
        return TreeNode(left = None, right = None, threshold = None, feature_idx = None, val = most_common)

    def build(self, x, y):
        classes_uq = np.unique(y)
        x = np.array(x)
        y = np.array(y)

        if len(y) < self.min_split or len(classes_uq) == 1:
            return self.create_leaf_node(y)

        f_index, threshold = self.find_best_split(x, y)
        if f_index is None:
            return self.create_leaf_node(y)

        left_idxs, right_idxs = self.split_idxs(x, f_index, threshold)

        l_node = self.build(x[left_idxs], y[left_idxs])
        r_node = self.build(x[right_idxs], y[right_idxs])

        return TreeNode(left=l_node, right=r_node, feature_idx=f_index, threshold=threshold, val = None)

    def fit(self, x, y):
        self.root = self.build(x, y)

    def single_predict(self, x, node):
        if node.val is not None:
            return node.val
        if x[node.feature_idx] <= node.threshold:
            return self.single_predict(x, node.left)
        else:
            return self.single_predict(x, node.right)


    def predict(self, x):
        X = np.array(x)
        predictions = []
        for x in X:
            predictions.append(self.single_predict(x, self.root))
        return predictions

    def score(self, x, y):
        predictions = self.predict(x)
        return accuracy_score(y, predictions)

    def get_params(self, deep = True):
        return {'min_split': self.min_split, 'min_leaf': self.min_leaf}

    def set_params(self, **parameters):
        for parameter, value in parameters.items():
            setattr(self, parameter, value)
        return self


