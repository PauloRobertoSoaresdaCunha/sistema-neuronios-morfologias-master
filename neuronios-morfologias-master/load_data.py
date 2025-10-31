'''
Created by Thyago Rodrigues on 09/07/2021
This file get swc files and makes neuron images
Any files cant be generate files
Change directories 
'''

import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

DATASET_IMAGE_PATH = 'data'


def cutt_image(img):
    left_point = 0
    right_point = img.shape[0]
    upper_point = 0
    bottom_point = img.shape[1]
    for i in range(int(img.shape[1]/2)):
        middle_point = int(img.shape[1]/2)
        j = img.shape[1]-1-i
        # print(i,j)
        if (img[middle_point, i] == 255):
            left_point = i + 1
        if (img[middle_point, j] == 255):
            right_point = j - 1
        if (img[middle_point, i] != 255 and img[middle_point, j] != 255):
            break

    for i in range(int(img.shape[0]/2)):
        middle_point = int(img.shape[0]/2)
        # print(i,j)
        j = img.shape[0]-1-i
        if (img[i, middle_point] == 255):
            upper_point = i + 1
        if (img[j, middle_point] == 255):
            bottom_point = j - 1
        if (img[i, middle_point] != 255 and img[j, middle_point] != 255):
            break

    return img[upper_point:bottom_point, left_point:right_point]


def get_train_test_val_images(directory):
    DATASET_IMAGE_PATH = 'data'
    data = []
    X = []
    y = []
    resized_img_array = []
    path_data = os.path.join(DATASET_IMAGE_PATH, directory)
    print(path_data)
    categories = os.listdir('data/'+directory)
    print(categories)
    for category in categories:
        print(category)
        path_morphology = os.path.join(path_data, category)

        class_set = np.zeros((len(categories),), dtype=int)
        class_set[categories.index(category)] = 1
        print(class_set)

        for img in os.listdir(path_morphology):
            try:
                img_array = cv2.imread(os.path.join(
                    path_morphology, img), cv2.IMREAD_GRAYSCALE)
                cutted_img = cutt_image(img_array)
                resized_img_array = cv2.resize(cutted_img, (400, 400))
                # data.append([img_array,class_set])
                X.append(resized_img_array)
                y.append(class_set)
                # plt.imshow(img_array,cmap='gray')
                # plt.plot()
                # plt.close()
            except Exception as e:
                print(e)
        print("Current data size: "+str(len(X)))
    return X, y, categories
