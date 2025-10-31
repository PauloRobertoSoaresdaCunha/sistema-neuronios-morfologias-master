'''
Created by Thyago Rodrigues on 18/06/2021
'''

import btmorph
import matplotlib.pyplot as plt
import numpy as np
import load_data
import os
import cnn_model
from datetime import date
from sklearn.utils import shuffle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, BatchNormalization
from tensorflow.keras.layers import Activation, Dropout, Flatten, Dense
from tensorflow.keras.losses import categorical_crossentropy
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.models import load_model





'''
data = "examples/data/v_e_moto1.CNG.swc"
swc_tree= btmorph.STree2()
swc_tree.read_SWC_tree_from_file(data)

neuron_file = open(data, 'r')
all_lines_file = neuron_file.read()
print(all_lines_file)

stats = btmorph.BTStats(swc_tree)
total_length = stats.total_length()
print("Total length:", total_length)

max_degree = stats.degree_of_node(swc_tree.get_root())
print("Max degree: ",max_degree)

no_terminals = stats.no_terminals()
print("Number of terminals: ", no_terminals)

bif_nodes = stats._bif_points
term_nodes = stats._end_points
all_nodes = stats._all_nodes
print("Bifurcation nodes:", len(bif_nodes))
print("Terminal nodes: ", len(term_nodes))
print("All nodes: ", len(all_nodes))

#PLOTS
plt.figure()
btmorph.plot_2D_SWC(data,)
plt.figure()
btmorph.plot_dendrogram(data)

btmorph.plot_2D_SWC(data,show_axis=False,color_scheme='default',depth='Y', show_radius=False)
btmorph.plot_2D_SWC(data,show_axis=False,color_scheme='neuromorpho')
plt.figure()

'''






X_train, y_train, labels = load_data.get_train_test_val_images('train')
X_val, y_val, _ = load_data.get_train_test_val_images('val')
X_test, y_test, _ = load_data.get_train_test_val_images('test')
    
X_train = np.array(X_train)
y_train = np.array(y_train)

X_val = np.array(X_val)
y_val = np.array(y_val)

X_test = np.array(X_test)
y_test = np.array(y_test)

print("Train")
print(X_train.shape)
print(y_test.shape)


print("Val")
print(X_val.shape)
print(y_val.shape)

print("Test")
print(X_test.shape)
print(y_test.shape)



img_rows, img_cols = 400, 400
input_shape = (img_rows, img_cols, 1)

X_train = X_train.reshape(X_train.shape[0], img_rows, img_cols, 1)
X_test = X_test.reshape(X_test.shape[0], img_rows, img_cols, 1)
X_val = X_val.reshape(X_val.shape[0], img_rows, img_cols, 1)

model = cnn_model.creat_model(y_test.shape[1],input_shape)

save_at = "models/model-{0}.hdf5".format(date.today())
save_best = ModelCheckpoint (save_at, monitor='val_accuracy', verbose=0, save_best_only=True, save_weights_only=False, mode='max')

X_train_shuffled, y_train_shuffled = shuffle(X_train,y_train)
X_val_shuffled, y_val_shuffled = shuffle(X_val,y_val)
'''
history = model.fit( X_train_shuffled, y_train_shuffled, 
                    epochs = 10, batch_size = 15, 
                    callbacks=[save_best], verbose=1, 
                    validation_data = (X_val_shuffled, y_val_shuffled))
'''
model = load_model('models/model-2021-08-11.hdf5')
X_test
# if error in X_test, try model.evaluate(X_test.reshape(-1, 150, 150, 1), y_test, verbose=1)
score = model.evaluate(X_test, y_test, verbose=1)
print('Accuracy score for test dataset: \n ', round((score[1]*100), 2), '%')