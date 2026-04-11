import numpy as np
import cv2

def get_probability(image):

    values , counts = np.unique(image , return_counts = True)
    probabilities = counts / np.size(image)
    return values , probabilities

def get_normalized_variance(image):
    variance = np.var(image)
    return 1/(1 + variance)

def get_skewness(image):
    values , probabilities = get_probability(image)
    return np.sum(((values - np.mean(image))**3) * probabilities)

def get_relative_flatness(image):
    values , probabilities = get_probability(image)
    return np.sum(((values - np.mean(image))**4) * probabilities)

def get_uniformity(image):
    values , probabilities = get_probability(image)
    return np.sum(probabilities**2)

def get_entropy(image):
    values , probabilities = get_probability(image)
    return -1 * np.sum(probabilities * np.log2(probabilities))


def get_image_descriptors(image):
    values, probabilities = get_probability(image)
    mean = np.mean(image)
    variance = np.var(image)
    std = np.sqrt(variance)

    smoothness = 1 - (1 / (1 + variance))

    if std > 0:
        skewness = np.sum(((values - mean) ** 3) * probabilities) / (std ** 3)
        flatness = np.sum(((values - mean) ** 4) * probabilities) / (std ** 4)
    else:
        skewness = 0.0
        flatness = 0.0


    uniformity = np.sum(probabilities ** 2)

    entropy = -1 * np.sum(probabilities * np.log2(probabilities))

    return  mean , variance , smoothness, skewness, flatness , uniformity, entropy
