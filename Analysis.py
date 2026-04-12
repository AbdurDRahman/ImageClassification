import cv2
import numpy as np

import Classification
from Scripts import *
from functions import *
from Visualization import *

train_path = "./EuroSAT Dataset/Train"
categories = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake"
]

dataset_features = {}

for category in categories:
    images, _ = load_images_from_folder(f"{train_path}/{category}")

    features = {
        "mean": [], "variance": [], "smoothness": [],
        "skewness": [], "flatness": [], "uniformity": [], "entropy": []
    }

    for img in images:
        stats = get_image_descriptors(img)

        for key, value in zip(features.keys(), stats):
            features[key].append(value)

    dataset_features[category] = features
keys = list(dataset_features.keys())
attributes = list(dataset_features[keys[0]].keys())


for category  in dataset_features:
    print(category + ": ")
    for key in dataset_features[category]:
        dataset_features[category][key] = get_box_values(dataset_features[category][key])
        print(key, ": ", dataset_features[category][key])

plot_box_plots(dataset_features , attributes )
