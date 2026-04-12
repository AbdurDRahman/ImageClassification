import numpy as np

from Analysis import *
from functions import *
from Scripts import *


def minmax_filtering(dataset_features, categories, attributes, image_attributes):
    valid_categories = categories.copy()  # Maintain one master list of valid options

    for attribute in attributes:
        # list(valid_categories) creates a temporary, frozen snapshot for the loop
        for category in list(valid_categories):
            min_val = dataset_features[category][attribute][0]
            max_val = dataset_features[category][attribute][4]
            img_val = image_attributes[attribute]

            # If the image fails the bounds, remove it from the master list
            if img_val < min_val or img_val > max_val:
                valid_categories.remove(category)
            if(len(valid_categories) < 2): break
        # Early exit if we've narrowed it down to 1 or 0
        if len(valid_categories) < 2:
            break

    return valid_categories
def score_based_filtering(dataset_features , categories , attributes , image_attributes):

    def minmax_normalize(data):

        denominator = max(data) - min(data)

        neumirator = lambda x: x - min(data)

        return list(map(lambda x: (neumirator(x) / denominator), data))



    categories = categories.copy()

    scores = {

    category: 0 for category in categories

    }



    for attribute in attributes:

        temp_scores = {}

        for category in categories:

            temp_scores[category] = abs(dataset_features[category][attribute][2] - image_attributes[attribute])

            keys , values = zip(*temp_scores.items())

            values = minmax_normalize(list(values))

            for i in range(len(values)): values[i] = 1 - values[i]

            zipped_list = dict(zip(keys, values))

        for key in scores :

            scores[key] = scores[key] + zipped_list[key]


        zipped_list = dict(zip(keys, values))

        for key in scores :
            scores[key] = scores[key] + zipped_list[key]

    top_5_dict = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:5])

    return top_5_dict




train_path = "./EuroSAT Dataset/Test/"
dataset_features , categories , attributes = get_analytic_dataset()
accuracy = []

for category in categories:
    results = {}
    images , _ = load_images_from_folder(train_path + category + "/")
    true_result = 0
    for image in images:

        image_attributes = dict(zip(attributes, get_image_descriptors(image)))
        result = score_based_filtering(dataset_features , categories , attributes , image_attributes)
        if result.get(category):
            true_result += 1
    print("actual category: ", category)

    accuracy.append(true_result/len(images))

print(np.mean(accuracy))
results = dict(zip(categories, accuracy))
for category in categories:
    print(category , ": ", results[category])




