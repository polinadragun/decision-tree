class TreeNode:
    def __init__(self, left, right, threshold, feature_idx, val):
        self.left = left
        self.right = right
        self.threshold = threshold
        self.feature_idx = feature_idx
        self.val = val

    def isLeaf(self):
        return self.val is not None

