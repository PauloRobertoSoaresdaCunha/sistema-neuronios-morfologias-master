'''
Created by Thyago Rodrigues on 09/07/2021
This file separate neuron images in:
train:
    class1:
        img1
        img2
        ...
    clas2:
        img1
        img2
        ...
    ...
test:
    class1:
        img1
        img2
        ...
    clas2:
        img1
        img2
        ...
    ...
val:
    class1:
        img1
        img2
        ...
    clas2:
        img1
        img2
        ...
    ...        
'''

import os
import splitfolders

DATASET_IMAGE_PATH = 'images/C-Elegans'
neuron_classes = os.listdir(DATASET_IMAGE_PATH)
print(neuron_classes)
output = "data"
splitfolders.ratio(DATASET_IMAGE_PATH, output=output, seed=42, ratio=(.8, .1, .1))