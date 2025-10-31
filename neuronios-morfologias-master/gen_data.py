'''
Created by Thyago Rodrigues on 18/06/2021
This file get swc files and makes neuron images
Any files cant be generate files
Change directories 
'''

import btmorph
import matplotlib.pyplot as plt
import os

# change directory here
cng_directory = 'CNGs/C-Elegans/buelow-somaticNervousSystem-somatic'
image_directory = 'images'

cng_files = os.listdir(cng_directory)
done = 0
failed = 0

for file in cng_files:
    try:

        btmorph.plot_2D_SWC(cng_directory+'/'+file,show_axis=False,color_scheme='neuromorpho',show_radius=False)
        plt.savefig(image_directory+'/'+file.replace(".swc",".png"))
        done += 1
    except:
        failed += 1
        print(failed)
    finally:
        plt.close()