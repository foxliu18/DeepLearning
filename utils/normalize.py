import numpy as np

def normalize(feature):
    """
    Normalize the data
    """
    data_mean = np.mean(feature, axis = 0)
    data_deviation = np.std(feature, axis = 0)
    data_normalized = np.copy(feature).astype(float)
    
    if feature.shape[0] > 1:
        data_normalized -= data_mean

    data_deviation[data_deviation == 0] = 1
    data_normalized /= data_deviation
    return data_normalized, data_mean, data_deviation   