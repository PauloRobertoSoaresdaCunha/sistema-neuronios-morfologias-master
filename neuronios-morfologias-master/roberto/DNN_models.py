import tensorflow as tf
import numpy as np
from tensorflow.keras.layers import Input, Dense, Flatten, LSTM, Dropout, Lambda
from tensorflow.keras.models import Model, Sequential 
import tensorflow.keras.optimizers as optimizers
from tensorflow.keras.losses import binary_crossentropy, MSE
import matplotlib.pyplot as plt
from keras import backend as K


'''
#######################################################################################
#############################FUNCTIONS RNN MODEL ######################################
#######################################################################################
'''

# The train data will contain the previous look_back observations for the nfeatures variables
# The test data will have the observation at time look_back+1

def Create_Train_Test_For_RNN(neuron_features,look_back):
    nsamples,nfeatures  = neuron_features.shape
    #print(nsamples,nfeatures)
    Train = np.zeros((nsamples-look_back,look_back,nfeatures))
    Test = np.zeros((nsamples-look_back,nfeatures))
    for i in np.arange(look_back,nsamples-1):     
        Train[i-look_back,:,:] = neuron_features[i-look_back:i,:]
        Test[i-look_back,:] = neuron_features[i+1,:]
    return Train,Test


def  RNN_definition(batch_size, look_back, nfeats):
     model = Sequential()
     model.add(LSTM(30,input_shape=(look_back, nfeats), return_sequences=True))
     model.add(Dropout(0.2))
     model.add(LSTM(56,  return_sequences=True)) #Roberto, it is necessary to set the return_sequences = True to add another layer
     model.add(Dropout(0.2))
     model.add(LSTM(30,  return_sequences=False))
     model.add(Dense(3))
     model.summary()

     adam = optimizers.Adam(lr=0.001, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.00001, amsgrad=False)
     model.compile(loss='mae', optimizer=adam)
     return model

 

def training_RNN(model,train_X,train_y, test_X, test_y, batch_size, epochs, verbose, shuffle): 

     #Added by Fábio to try to save the model

    #filepath = "weights-improvement-{epoch:02d}-{loss:.4f}-bigger.hdf5"
    #checkpoint = ModelCheckpoint(
    #        filepath,
    #        monitor='loss',
    #        verbose=0,
    #        save_best_only=True,
    #        mode='min'
    #    )
    
    #callbacks_list = [checkpoint]

    # fit network
    history = model.fit(train_X, train_y, validation_data = (test_X, test_y), batch_size=batch_size,
                    epochs=500, verbose=2, shuffle=False) 
    return history 

def make_prediction(model,data):
    prediction =  model.predict(data)
    return prediction
  

def Visualize_Training_History(history):    
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='test')
    plt.legend()
    plt.show()
    

def Visualize_Reconstructions(neuron,train_prediction,test_prediction):
    
    fig, (ax1, ax2,ax3) = plt.subplots(1, 3)
    fig.suptitle('Original neuron  (x,y), (x,z), (y,z)')
    ax1.plot(neuron[:,0], neuron[:,1],'b.')
    ax2.plot(neuron[:,0], neuron[:,2],'b.')
    ax3.plot(neuron[:,1], neuron[:,2],'b.')
    plt.show()

    fig, (ax1, ax2,ax3) = plt.subplots(1, 3)
    fig.suptitle('Prediction for train neuron (x,y), (x,z), (y,z)')
    ax1.plot(train_prediction[:,0], train_prediction[:,1],'r.')
    ax2.plot(train_prediction[:,0], train_prediction[:,2],'r.')
    ax3.plot(train_prediction[:,1], train_prediction[:,2],'r.')
    plt.show()

    fig, (ax1, ax2,ax3) = plt.subplots(1, 3)
    fig.suptitle('Prediction for test neuron (x,y), (x,z), (y,z)')
    ax1.plot(test_prediction[:,0], test_prediction[:,1],'g.')
    ax2.plot(test_prediction[:,0], test_prediction[:,2],'g.')
    ax3.plot(test_prediction[:,1], test_prediction[:,2],'g.')
    plt.show()


'''
#######################################################################################
#############################FUNCTIONS MLP MODEL ######################################
#######################################################################################
'''

# The train data will contain the x,y,z for each point
# The test data will contain the px,py,pz for each point 

# All the data is used for training except the first node that is assumed
# to have no parent
def Create_Train_Test_For_MLP(neuron_features,indices_parents):
    nsamples,nfeatures  = neuron_features.shape
    #print(nsamples,nfeatures)
    Train = neuron_features[1:,:]
    Test = neuron_features[indices_parents[1:],:]    
    return Train,Test


def  MLP_definition(nfeatures):
    # The model is declared
    model = Sequential()

    # The hidden layer is declared and we specify the number of inputs to this layer
    model.add(Dense(50, activation='relu', input_shape=(nfeatures,)))

    model.add(Dropout(0.5))

    # In all the subsequent layers we do not need to specify the number of inputs
    # since it is assumed that the network gets as inputs the output of the previous layer
    model.add(Dense(25, activation='relu'))

    model.add(Dropout(0.5))

    # In all the subsequent layers we do not need to specify the number of inputs
    # since it is assumed that the network gets as inputs the output of the previous layer
    model.add(Dense(3))


    # The selected optimizer is 'Adam'. Other choices are possible.
    model.compile(loss='mae', optimizer='adam')   

    # A summary of the model is printed
    print(model.summary())

    return model

def training_MLP(model,train_X,train_y, test_X, test_y, batch_size, epochs, verbose, shuffle):
                 # fit network
                 history = model.fit(train_X, train_y, validation_data = (test_X, test_y), 
                                     batch_size=batch_size, epochs=epochs, verbose=verbose, shuffle=shuffle)
                 return  history


 
'''
#######################################################################################
#############################FUNCTIONS VAE MODEL ######################################
#######################################################################################
'''

# The train data will contain the x,y,z for each point
# The test data will contain the px,py,pz for each point 

# All the data is used for training except the first node that is assumed
# to have no parent
def Create_Train_Test_For_VAE(neuron_features,indices_parents):
    nsamples,nfeatures  = neuron_features.shape
    #print(nsamples,nfeatures)
    Train = neuron_features[1:,:]
    Test = neuron_features[indices_parents[1:],:]    
    return Train,Test


def sampling(args):
    z_mean, z_log_sigma, latent_dim = args
    epsilon = K.random_normal(shape=(K.shape(z_mean)[0], latent_dim),mean=0., stddev=0.1)
    return z_mean + K.exp(z_log_sigma) * epsilon

def vae_loss(x, x_decoded_mean):
    xent_loss = binary_crossentropy(x, x_decoded_mean)
    kl_loss = - 0.5 * K.mean(1 + z_log_sigma - K.square(z_mean) - K.exp(z_log_sigma), axis=-1)
    return xent_loss + kl_loss

def VAE_definition(batch_size,original_dim,intermediate_dim,latent_dim):

     # Input to the encoder
     inputs = Input(shape=(original_dim,))
     h = Dense(intermediate_dim, activation='relu')(inputs)
     z_mean = Dense(latent_dim)(h)
     z_log_sigma = Dense(latent_dim)(h)

     z = Lambda(sampling)([z_mean, z_log_sigma, latent_dim])

     # Create encoder
     encoder = Model(inputs, [z_mean, z_log_sigma, z], name='encoder')


     # Create decoder
     latent_inputs = Input(shape=(latent_dim,), name='z_sampling')
     x = Dense(intermediate_dim, activation='relu')(latent_inputs)
     outputs = Dense(original_dim, activation='sigmoid')(x)
     decoder = Model(latent_inputs, outputs, name='decoder')

     # instantiate VAE model
     outputs = decoder(encoder(inputs)[2])
     vae = Model(inputs, outputs, name='vae_mlp')

     

     reconstruction_loss = sparse_categorical_crossentropy(inputs, outputs)

     reconstruction_loss *= original_dim
     kl_loss = 1 + z_log_sigma - K.square(z_mean) - K.exp(z_log_sigma)
     kl_loss = K.sum(kl_loss, axis=-1)
     kl_loss *= -0.5
     vae_loss = K.mean(reconstruction_loss + kl_loss)     
     vae.add_loss(vae_loss)

     
     vae.compile(optimizer='adam')

     return [vae,encoder,decoder]
 

def training_VAE(model,train_X,train_y, test_X, test_y, batch_size, epochs, verbose, shuffle):
    print("Epochs", epochs)
    history = model.fit(train_X, train_y,epochs=epochs,batch_size=batch_size,validation_data=(test_X, test_X),
                        verbose=verbose,shuffle=shuffle)
    return  history

def Visualize_Latent_Space(encoder,test_X, batch_size):
    x_test_encoded = encoder.predict(test_X, batch_size=batch_size)[2] # The first two elements are mu, sigma, then z
    plt.figure(figsize=(6, 6))
    plt.scatter(x_test_encoded[:, 0], x_test_encoded[:, 1], c='b')
    plt.colorbar()
    plt.show()

def Sample_Neuron(decoder,n_samples, batch_size, original_dim,latent_dim):    
    samples = np.zeros((n_samples,original_dim))   
    for i in range(n_samples):        
        z = np.random.normal(np.zeros((latent_dim)), 0.1*np.ones((latent_dim)))
        z_input  = np.array([[z]])
        samples[i,:] = decoder.predict(z_input)
    return samples



