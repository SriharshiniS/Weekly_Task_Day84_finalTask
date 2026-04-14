import numpy as np

class MatrixFactorization:
    def __init__(self, R, K=10, lr=0.01, reg=0.01, epochs=20):
        self.R = R
        self.num_users, self.num_items = R.shape
        self.K = K
        self.lr = lr
        self.reg = reg
        self.epochs = epochs

    def train(self):
        self.P = np.random.normal(scale=1./self.K, size=(self.num_users, self.K))
        self.Q = np.random.normal(scale=1./self.K, size=(self.num_items, self.K))

        for _ in range(self.epochs):
            for i in range(self.num_users):
                for j in range(self.num_items):
                    if self.R[i][j] > 0:
                        error = self.R[i][j] - np.dot(self.P[i], self.Q[j])
                        self.P[i] += self.lr * (error * self.Q[j] - self.reg * self.P[i])
                        self.Q[j] += self.lr * (error * self.P[i] - self.reg * self.Q[j])

    def predict(self):
        return np.dot(self.P, self.Q.T)