def train_logistic_regression(X, y, lr=0.1, steps=1000):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    X = np.asarray(X, float)
    y = np.asarray(y, float)
    N, D = X.shape
    m = np.zeros(D)
    c = 0.0

    for _ in range(steps):
        logits = X @ m + c
        preds = sigmoid(logits)
        grad_m = X.T @ (preds - y) / N
        grad_c = np.mean(preds - y)
        m -= lr * grad_m
        c -= lr * grad_c
    return m,c 
        