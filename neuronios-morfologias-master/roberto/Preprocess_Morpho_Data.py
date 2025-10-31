
import pandas as pd 
import numpy as np
import glob

from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error


# Read_Neurons read all .swc neuron files in the directory files_path
# and outputs a list of neurons, where each neuron is represented as a pandas object

def Read_Neurons(files_path):
    columns = [1,2,3,4,5,6,7]
    column_names=['node','type', 'x', 'y','z', 'radius', 'parent_node']
    df = pd.DataFrame(columns=column_names)
    print(files_path+"/.swc")
    all_neurons = []
    for file in glob.glob(files_path+"/*.swc"):    
        print(file)
        df_ = pd.read_csv(file, sep=' ', comment="#", usecols=columns, header=None, names=column_names)        
        df_.head(5)
        all_neurons.append(df_)
    return  all_neurons


'''
Normalizing the dataset
The following functions make transformations to the original dataframes. Two types of normalizations are implemented.
Normalize_Neuron_Data: That puts all the values of all fields of a neuron between 0 and 1 (although it could also be between -1 and 1)
Standardize_Neuron_Data: Puts the mean of all the variables to zero and std to 1
'''
def Convert_Neurons_To_Numpy(List_Neurons):
    Neurons_as_NP = [] 
    for df in List_Neurons:
        neuron_as_array = np.array(df)
        Neurons_as_NP.append(neuron_as_array)
    return  Neurons_as_NP


def Standardize_Neuron_Data(List_Neurons):
    scaler = preprocessing.StandardScaler()

    Standarized_Neurons_as_NP = [] 
    for neuron in List_Neurons:
        scaler.fit(neuron)
        std_neuron = scaler.transform(neuron)
        Standarized_Neurons_as_NP.append(std_neuron)
    return  Standarized_Neurons_as_NP


def Normalize_Neuron_Data(List_Neurons):
    scaler = preprocessing.MinMaxScaler()

    Normalized_Neurons_as_NP = [] 
    for neuron in List_Neurons:
        scaler.fit(neuron)
        nml_neuron = scaler.transform(neuron)
        Normalized_Neurons_as_NP.append(nml_neuron)
    return  Normalized_Neurons_as_NP


# Auxiliary function to select a set of indices (e.g., [2:5])
def Select_Features(List_Neurons,feat_indices):
    Red_Neurons = [] 
    for neuron in List_Neurons:       
        Red_Neurons.append(neuron[:,feat_indices])
    return  Red_Neurons
