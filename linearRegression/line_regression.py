import numpy as np
from linearRegression.utils import prepare_for_train

class LineRegression:

    def __init__(self, data, labels, polynomial_degree = 0, sinusoid_degree = 0, normalize_data =True):
        (data_processed,
         feature_mean,
         feature_deviation) = prepare_for_train(data, labels, polynomial_degree=0, sinusoid_degree=0, normalize_data=True)
        self.data = data_processed
        self.feature_mean = feature_mean
        self.feature_deviation = feature_deviation

        self.labels = labels
        self.polynomial_degree = polynomial_degree
        self.sinusoid_degree = sinusoid_degree
        self.normalize_data = normalize_data

        num_feature = self.data.shape[1]
        self.theta = np.zeros((num_feature,1))

    def train(self, alpha, num_iterations = 500):
        cost_history = self.gradient_descent(alpha, num_iterations)
        return self.theta, cost_history

    def gradient_descent(self, alpha, num_iterations):
        cost_history = []
        for _ in range(num_iterations):
            self.gradient_step(alpha)
            cost_history.append(self.cost_function(self.data, self.labels))
        return cost_history

    def gradient_step(self, alpha):
        num_examples = self.data.shape[0]
        predictions = LineRegression.hypothesis(self.data, self.theta)
        delta = predictions - self.labels
        theta = self.theta
        theta = theta -alpha * (1/num_examples)*(np.dot(delta.T,  self.data)).T
        self.theta = theta

    def cost_function(self, data, labels):
        num_examples = self.data.shape[0]
        delta = LineRegression.hypothesis(data, self.theta) - labels
        cost = (1/2)* np.dot(delta.T, delta)/num_examples
        return cost[0][0]


    @staticmethod
    def hypothesis( data, theta):
        predictions = np.dot(data, theta)
        return predictions

    def get_cost(self, data, labels):
        data_processed = prepare_for_train(data, self.polynomial_degree, self.sinusoid_degree, self.normalize_data)[0]
        return self.cost_function(data_processed, labels)

    def predict(self, data):
        data_processed = prepare_for_train(data, self.labels, self.polynomial_degree, self.sinusoid_degree, self.normalize_data)[0]
        predictions = LineRegression.hypothesis(data_processed, self.theta)
        return predictions