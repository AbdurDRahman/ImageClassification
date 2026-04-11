import cv2
import os
import numpy as np


def load_images_from_folder(folder_path, size=(512, 512), grayscale=True):
    """
    Scans a folder, loads all images, and returns a list of (image, filename).
    Using a tuple (img, name) is better so you don't lose track of which is which.
    """
    images = []
    filenames = []

    # Get all files and sort them to keep them in order
    files = sorted(os.listdir(folder_path))

    for filename in files:
        # Check if the file is an image
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
            img_path = os.path.join(folder_path, filename)

            mode = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
            img = cv2.imread(img_path, mode)

            if img is not None:
                # Resize if needed (Standard for datasets like Drishti-GS)
                img = cv2.resize(img, size)
                images.append(img)
                filenames.append(filename)
            else:
                print(f"Warning: Could not read {filename}")

    return images, filenames

def save_images_to_folder(images, filenames, output_folder, prefix=""):
    """
    Saves a list of images using a list of filenames into the target folder.
    """
    # Create the folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created directory: {output_folder}")

    for img, name in zip(images, filenames):
        # Construct new name: e.g., "proc_image1.png"
        save_name = prefix + name
        save_path = os.path.join(output_folder, save_name)

        cv2.imwrite(save_path, img)

    print(f"Successfully saved {len(images)} images to {output_folder}")
