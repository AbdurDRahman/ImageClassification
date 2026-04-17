from matplotlib import category

from Scripts import *
import numpy as np
import cv2
from Analysis import plot_box_plots
from functions import *

from functions import sharpen_image
def apply_kmeans(image, K=4):

    data = image.reshape((-1, 1 if len(image.shape)==2 else 3))
    data = np.float32(data)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

    ret, label, center = cv2.kmeans(data, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    center = np.uint8(center)
    res = center[label.flatten()]
    return res.reshape((image.shape))

def canny(img):
    # 2. Apply Gaussian Blur to reduce noise (highly recommended)
    blurred = cv2.GaussianBlur(img, (5, 5), 0)

    # 3. Apply Canny Edge Detection
    # Syntax: cv2.Canny(image, low_threshold, high_threshold)
    edges = cv2.Canny(blurred, 40, 42)
    return edges

def visualize_lines(original_image, lines):
    # 1. Create a copy to avoid permanently drawing on your raw data
    # If your original image is grayscale, we must convert it to BGR
    # to draw colored (red) lines on it.
    if len(original_image.shape) == 2:
        visual_img = cv2.cvtColor(original_image, cv2.COLOR_GRAY2BGR)
    else:
        visual_img = original_image.copy()

    # 2. Iterate through the array of lines and draw them
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            # cv2.line(image, start_point, end_point, color(B,G,R), thickness)
            # Drawing a distinct Red line with a thickness of 2 pixels
            cv2.line(visual_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return visual_img


def filter_spaghetti_noise(noisy_edge_map, straightness_threshold=0.3):
    # 1. Find all contours in the noisy image
    contours, _ = cv2.findContours(noisy_edge_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 2. Create a pitch-black canvas to draw the survivors
    clean_mask = np.zeros_like(noisy_edge_map)

    for cnt in contours:
        # Calculate the physical length of the contour
        length = cv2.arcLength(cnt, closed=False)

        # Ignore microscopic 1-5 pixel dust immediately to avoid divide-by-zero
        if length < 5:
            continue

        # Get the bounding box and calculate its diagonal
        x, y, w, h = cv2.boundingRect(cnt)
        bounding_diagonal = np.sqrt(w ** 2 + h ** 2)

        # Calculate the ratio.
        # (Note: OpenCV contours on 1px lines trace down and back up,
        # so a perfectly straight line has a ratio of ~0.5)
        ratio = bounding_diagonal / length

        # If the ratio is high, it's a structural curve (Highway/River).
        # If the ratio is very low, it's tightly wound noise (Pasture).
        if ratio > straightness_threshold:
            # Draw the surviving contour onto the clean mask in pure white
            cv2.drawContours(clean_mask, [cnt], -1, 255, 1)

    return clean_mask

def get_highway_longest_line(image):
    def canny(img):
        # 2. Apply Gaussian Blur to reduce noise (highly recommended)
        blurred = cv2.GaussianBlur(img, (5, 5), 0)

        # 3. Apply Canny Edge Detection
        # Syntax: cv2.Canny(image, low_threshold, high_threshold)
        edges = cv2.Canny(blurred, 4, 14)
        return edges
    # Parameters optimized to find massive structural lines
    rho = 1
    theta = np.pi / 180
    threshold = 40
    min_line_length = 300     # Drops small noise segments
    max_line_gap = 15 # Bridges gaps caused by shadows/occlusion

    lines = cv2.HoughLinesP(
        canny(image),
        rho,
        theta,
        threshold,
        np.array([]),
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )
    return lines

    # Return 0 if the algorithm found absolutely no straight lines
    if lines is None:
        return 0.0

    longest_single_line = 0

    for line in lines:
        for x1, y1, x2, y2 in line:
            # Calculate physical pixel length of the segment
            length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

            if length > longest_single_line:
                longest_single_line = length

    return longest_single_line
# --- Example Usage in your pipeline ---
def get_arc_len_img(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_length = 0
    for cnt in contours:
        # Measure the specific contour (cnt), NOT the image
        length = cv2.arcLength(cnt, closed=False)
        if length > max_length:
            max_length = length
    return max_length

train_path = ("./EuroSAT Dataset/Train/Highway")
images , _ = load_images_from_folder(train_path)
for image in images:
    img = (canny(apply_kmeans(image)))
    cv2.imshow("road", img)
    print(get_arc_len_img(img))
    cv2.waitKey(0)
# categories = ["Highway" , "AnnualCrop" , "HerbaceousVegetation" , "Industrial" ,  "Residential"]
# dataset_features = {}
# for category in categories:
#     images, _ = load_images_from_folder(f"{train_path}/{category}")
#     longest_single_lines =  []
#     for img in images:
#         longest_single_lines.append(get_arc_len_img((canny(img))))
#     dataset_features[category] = {}
#     dataset_features[category]["line_size"] = get_box_values(longest_single_lines)
# plot_box_plots(dataset_features , ["line_size"])
#
