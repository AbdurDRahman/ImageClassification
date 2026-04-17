import cv2
import numpy as np
from Scripts import *
from functions import *
from Visualization import *


def get_analytic_dataset():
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
        for key in dataset_features[category]:
            dataset_features[category][key] = get_box_values(dataset_features[category][key])
    return dataset_features , categories , attributes

def canny(img):
    # 2. Apply Gaussian Blur to reduce noise (highly recommended)
    blurred = cv2.GaussianBlur(img, (9, 9),    0)

    # 3. Apply Canny Edge Detection
    # Syntax: cv2.Canny(image, low_threshold, high_threshold)
    edges = cv2.Canny(blurred, 45, 50)
    return edges


def get_edge_analytics_dataset():
    train_path = "./EuroSAT Dataset/Train"
    categories = [
        "Pasture",
        "River"
    ]
    result = {}
    for category in categories:
        images, _ = load_images_from_folder(f"{train_path}/{category}")
        arc_lengths = []
        for img in images:
            arc_lengths.append(get_arc_len_img(img))
        result[category] = {}
        result[category]["arc_length"] = get_box_values(arc_lengths)
    return result


def get_arc_len_img(img):
    edges = canny(apply_kmeans(img,2))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_length = 0
    for cnt in contours:
        # Measure the specific contour (cnt), NOT the image
        length = cv2.arcLength(cnt, closed=False)
        if length > max_length:
            max_length = length
    return max_length


def plot_analyzed_data():
    dataset_features, categories, attributes = get_analytic_dataset()
    new_dataset_features = get_edge_analytics_dataset()
    white_pixels_data_set = get_num_edges_data(["SeaLake" , "Forest" ])

    plot_box_plots(dataset_features , attributes )

    plot_box_plots(new_dataset_features , ["arc_length"])
    plot_box_plots(white_pixels_data_set , ["white_pixels"])

#
# plot_analyzed_data()

def get_num_white_pixels(img):
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    edges = cv2.Canny(blurred, 4, 15)
    return cv2.countNonZero(edges)

def get_num_edges_data(categories):
    train_path = "./EuroSAT Dataset/Train"
    dataset_features = {}
    for category in categories:
        images, _ = load_images_from_folder(f"{train_path}/{category}")
        white_pixels = []
        for img in images:
            white_pixels.append(get_num_white_pixels(img))
        dataset_features[category] = {}
        dataset_features[category]["white_pixels"] = get_box_values(white_pixels)
    return dataset_features

if __name__ == "__main__":
    # Put the function you want to run here
    plot_analyzed_data()