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
        if denominator == 0: return [0] * len(data)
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

    top_3_dict = dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:5])

    return top_3_dict


train_path = "./EuroSAT Dataset/Test/"
dataset_features , categories , attributes = get_analytic_dataset()
accuracy = []
edges_data_pasture_river = get_edge_analytics_dataset()
white_pixels_data = get_num_edges_data(["SeaLake" , "Pasture" , "Forest"])
mistaked_categories = {}


for category in categories:
    results = {}
    images , _ = load_images_from_folder(train_path + category + "/")
    true_result = 0
    mistaked_categories = {}

    for image in images:
        final_result = ""
        image_attributes = dict(zip(attributes, get_image_descriptors(image)))
        result = score_based_filtering(dataset_features , categories , attributes , image_attributes)

        # if result.get("Pasture") and result.get("SeaLake") :
        #     white_pixels = get_num_white_pixels(image)
        #     min_pasture_white_pixels = white_pixels_data["Pasture"]["white_pixels"][1]
        #     if white_pixels < min_pasture_white_pixels :
        #         result.pop("Pasture")

        if result.get("Pasture") and result.get("River") :
            arc_len = get_arc_len_img(image)
            if arc_len > edges_data_pasture_river["Pasture"]["arc_length"][3]:
                result.pop("Pasture")
            else:
                result.pop("River")


            # if arc_len > edges_data_pasture_river["Pasture"]["arc_length"][2]:
            #     result.pop("Pasture")
            # if arc_len < edges_data_pasture_river["River"]["arc_length"][1]:
            #     result.pop("River")

        if result.get("Forest") and result.get("SeaLake"):
            smoothness = image_attributes["smoothness"]
            uniformity = image_attributes["uniformity"]
            white_pixels = get_num_white_pixels(image)
            q1_num_white_pixels = white_pixels_data["Forest"]["white_pixels"][0]
            q1_forest_smoothess = dataset_features["Forest"]["smoothness"][0]
            q3_forest_uniformity = dataset_features["Forest"]["uniformity"][4]

            if smoothness < q1_forest_smoothess or uniformity > q3_forest_uniformity or white_pixels < q1_num_white_pixels:
                result.pop("Forest")

        # if result.get("Highway"):
        #     result.pop("Highway")

        final_result = list(result.keys())[0]
        if final_result == category:

            true_result += 1
        else:
            if mistaked_categories.get(final_result):
                mistaked_categories[final_result] += 1
            else:
                mistaked_categories[final_result] = 1


    # print("actual category: ", category)
    # print(mistaked_categories)

    accuracy.append(true_result/len(images))

print(np.mean(accuracy))
results = dict(zip(categories, accuracy))
for category in categories:
    print(category , ": ", results[category])




