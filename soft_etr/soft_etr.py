"""Differentiable (soft) ExtraTrees regressor in PyTorch.

Train a normal scikit-learn ExtraTreesRegressor, then wrap each fitted tree in a
differentiable surrogate. Every hard split

    x_j <= threshold

is replaced by a soft routing probability

    p_left = sigmoid(alpha * (threshold - x_j))

so the whole ensemble becomes a smooth function of the input and you can take
gradients / Jacobians through it with autograd.

  alpha = 5    very smooth
  alpha = 20   good starting point
  alpha = 50   closer to a hard tree, spikier gradients

Standardize features first, otherwise alpha is hard to tune.
"""

import numpy as np
import torch
import torch.nn as nn

from sklearn.ensemble import ExtraTreesRegressor


class SoftDecisionTree(nn.Module):
    def __init__(self, sklearn_tree, alpha=20.0):
        super().__init__()

        tree = sklearn_tree.tree_

        self.feature = torch.tensor(tree.feature, dtype=torch.long)
        self.threshold = torch.tensor(tree.threshold, dtype=torch.float32)
        self.children_left = tree.children_left
        self.children_right = tree.children_right

        self.values = torch.tensor(
            tree.value.squeeze(),
            dtype=torch.float32,
        )

        self.alpha = alpha
        self.n_nodes = tree.node_count

        self.leaf_indices = [
            i
            for i in range(self.n_nodes)
            if self.children_left[i] == self.children_right[i]
        ]

        self.paths = [self._get_path_to_leaf(i) for i in self.leaf_indices]

    def _get_path_to_leaf(self, leaf):
        path = []

        def recurse(node, current_path):
            if node == leaf:
                path.extend(current_path)
                return True

            left = self.children_left[node]
            right = self.children_right[node]

            if left != right:
                if recurse(left, current_path + [(node, "left")]):
                    return True
                if recurse(right, current_path + [(node, "right")]):
                    return True

            return False

        recurse(0, [])
        return path

    def forward(self, x):
        """x shape: [batch, n_features]"""

        batch_size = x.shape[0]
        output = torch.zeros(batch_size, dtype=x.dtype, device=x.device)

        feature = self.feature.to(x.device)
        threshold = self.threshold.to(x.device)
        values = self.values.to(x.device)

        for leaf_idx, path in zip(self.leaf_indices, self.paths):
            prob = torch.ones(batch_size, dtype=x.dtype, device=x.device)

            for node, direction in path:
                j = feature[node]
                t = threshold[node]

                # hard condition was: x_j <= threshold
                p_left = torch.sigmoid(self.alpha * (t - x[:, j]))

                if direction == "left":
                    prob = prob * p_left
                else:
                    prob = prob * (1.0 - p_left)

            output = output + prob * values[leaf_idx]

        return output


class SoftExtraTreesRegressor(nn.Module):
    def __init__(self, etr_model, alpha=20.0):
        super().__init__()
        self.trees = nn.ModuleList(
            [
                SoftDecisionTree(estimator, alpha=alpha)
                for estimator in etr_model.estimators_
            ]
        )

    def forward(self, x):
        preds = torch.stack([tree(x) for tree in self.trees], dim=0)
        return preds.mean(dim=0)


def _demo():
    from sklearn.datasets import make_regression
    from sklearn.preprocessing import StandardScaler

    # 1. Train a normal ExtraTreesRegressor
    X, y = make_regression(n_samples=1000, n_features=10, noise=0.2, random_state=0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    etr = ExtraTreesRegressor(n_estimators=50, max_depth=5, random_state=0)
    etr.fit(X_scaled, y)

    # 2. Build the differentiable soft ensemble
    soft_etr = SoftExtraTreesRegressor(etr, alpha=20.0)

    # 3. Compare hard ETR vs soft ETR
    x_test_np = X_scaled[:5]
    x_test = torch.tensor(x_test_np, dtype=torch.float32)

    with torch.no_grad():
        hard_pred = etr.predict(x_test_np)
        soft_pred = soft_etr(x_test).numpy()

    print("Hard ETR: ", np.array2string(hard_pred, precision=3))
    print("Soft ETR: ", np.array2string(soft_pred, precision=3))
    print("Abs error:", np.array2string(np.abs(hard_pred - soft_pred), precision=3))

    # 4. Compute the Jacobian of a single prediction w.r.t. its input features
    x0 = torch.tensor(X_scaled[0:1], dtype=torch.float32, requires_grad=True)
    y0 = soft_etr(x0)
    jacobian = torch.autograd.grad(
        outputs=y0,
        inputs=x0,
        grad_outputs=torch.ones_like(y0),
        create_graph=True,
    )[0]

    print("\nPrediction:   ", round(y0.item(), 4))
    print("Jacobian shape:", tuple(jacobian.shape))
    print("Jacobian:     ", np.array2string(jacobian.detach().numpy(), precision=3))


if __name__ == "__main__":
    _demo()
