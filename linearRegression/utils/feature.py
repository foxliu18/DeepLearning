import numpy as np

from linearRegression.utils.normalize import normalize


def generate_sinusoids(data_normalized, sinusoid_degree):
    pass


def generate_polynomials(data_normalized, polynomial_degree, normalize_data):
    pass


def prepare_for_train(data, labels, polynomial_degree = 0, sinusoid_degree = 0, normalize_data = 0):
    num_examples = data.shape[0]
    data_processed = np.copy(data)
    features_mean = 0
    features_deviation = 0
    data_normalized = data_processed
    if normalize_data:
        data_normalized, features_mean, features_deviation \
            = normalize(data_processed)
    
    if sinusoid_degree > 0:
        sinusoids = generate_sinusoids(data_normalized, sinusoid_degree)
        data_processed = np.concatenate((data_processed, sinusoids), axis = 1)

    if polynomial_degree > 0:
        polynomials = generate_polynomials(data_normalized, polynomial_degree, normalize_data)
        data_processed = np.concatenate((data_processed, polynomials), axis = 1)
    #  加一列 1方便矩阵运算
    data_processed = np.hstack((np.ones((num_examples, 1)), data_processed))
    return data_processed, features_mean, features_deviation
