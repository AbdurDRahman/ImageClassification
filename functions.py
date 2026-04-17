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

def get_box_values(arr):
    arr = np.sort(arr)
    median = np.median(arr)
    mean = np.mean(arr)
    std = np.std(arr)
    n = len(arr)
    mid = n // 2

    # Q2 (Median)
    q2 = np.median(arr)

    # Q1: Median of pixels[:mid]
    # Q3: Median of pixels[mid:] if even, pixels[mid+1:] if odd
    if n % 2 == 0:
         q1 = np.median(arr[:mid])
         q3 = np.median(arr[mid:])
    else:
        q1 = np.median(arr[:mid])
        q3 = np.median(arr[mid + 1:])
    IQR = q3 - q1
    minimum = q1 - (IQR * 1.5)
    minimum = max(np.min(arr), minimum)
    maximum = min(q3 + (IQR * 1.5), np.max(arr))
    return minimum  , q1, q2 , q3 , maximum , mean , std

def sharpen_image(image, strength=1.0):
    """
    Sharpens image using a Laplacian kernel.
    strength: Multiplier for the edge mask (1.0 is standard).
    """
    kernel = np.array([[-1, -1, -1],
                       [-1, 8, -1],
                       [-1, -1, -1]], dtype=np.float32)

    edges = cv2.filter2D(image.astype(np.float32), -1, kernel)

    sharpened = image.astype(np.float32) + (edges * strength)

    return np.clip(sharpened, 0, 255).astype(np.uint8)


def Histogram(img):
    # Faster than nested loops:
    hist = np.zeros(256)
    for pixel in img.ravel():
        hist[pixel] += 1
    return hist

def PDF(histogram):
    total_pixels = np.sum(histogram)
    return [x / total_pixels for x in histogram]

def CDF(pdf):
    return np.cumsum(pdf)

def apply_histogram_equalization(image):
    """Full pipeline: returns the equalized image."""
    hist = Histogram(image)
    pdf_vals = PDF(hist)
    cdf_vals = CDF(pdf_vals)

    # Create the mapping (0-255)
    # This is essentially your 'normalize' function
    transform_map = np.round(cdf_vals * 255).astype(np.uint8)

    # Mapping the image values (Fastest method)
    # transform_map[image] uses the pixel value as an index into the map
    equalized_img = transform_map[image]

    return equalized_img

def apply_kmeans(image, K=4):
    """
    K: Number of clusters (colors)
    """
    # 1. Pre-process: Flatten the image into a list of RGB/Grayscale pixels
    # Reshape from (rows, cols, channels) to (N, channels)
    data = image.reshape((-1, 1 if len(image.shape)==2 else 3))
    data = np.float32(data)

    # 2. Define criteria: (type, max_iter, epsilon)
    # Stop if it runs 10 iterations OR if centers move less than 1.0 pixel
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

    # 3. Apply KMeans
    # flags: how to choose initial centers (Random vs Kmeans++)
    ret, label, center = cv2.kmeans(data, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    # 4. Post-process: Convert back to uint8 and reshape to original image dimensions
    center = np.uint8(center)
    res = center[label.flatten()]
    return res.reshape((image.shape))
