from roberto.DNN_models import *
from roberto.Preprocess_Morpho_Data import *

files_path = 'CNGs/C-Elegans/buelow-somaticNervousSystem-somatic'
all_neurons = Read_Neurons(files_path)
number_neurons = len(all_neurons) 
print('\n\n A total of %s neurons have been loaded successfuly!'%number_neurons)

Neurons_as_NP = Convert_Neurons_To_Numpy(all_neurons)
std_Neurons_as_NP = Standardize_Neuron_Data(Neurons_as_NP)
nml_Neurons_as_NP = Normalize_Neuron_Data(Neurons_as_NP)
Red_Neurons = Select_Features(Neurons_as_NP,np.arange(2,5))
print(Red_Neurons[1].shape)


