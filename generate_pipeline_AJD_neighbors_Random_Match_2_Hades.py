import pandas as pd
import numpy as np
from sklearn import manifold
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from itertools import combinations
from multiprocessing import Pool
import umap
import random
import os
import sys
import csv
import smtplib
import copy

def neighbors(data, k=20):
    # for a given dataset, finds the k nearest neighbors for each point
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree',n_jobs=-1).fit(data)
    distances, indices = nbrs.kneighbors()
    return indices

def jaccard(A,B):
    # for two sets A and B, finds the Jaccard distance J between A and B
    A = set(A)
    B = set(B)
    union = list(A|B)
    intersection = list(A & B)
    J = ((len(union) - len(intersection))/(len(union)))
    return(J)
def get_AJD(NA,NB):
    num_neigh=NA.shape[1]
    total_JD=0
    for i in range(NA.shape[0]):
        total_JD+= jaccard(NA[i,:],NB[i,:])
    total_JD/= NA.shape[0]
    return total_JD

def get_AJD_Random(NA,NB,map1, map2):
    num_neigh=NA.shape[1]
    total_JD=0
    for i in range(NA.shape[0]):
        total_JD+= jaccard(NA[map1[i],:],NB[map2[i],:])
    total_JD/= NA.shape[0]
    return total_JD


def NDR(data,method,dim,n_neighbors=100):
    if method == 'standard_LLE':
        embedding = manifold.LocallyLinearEmbedding(n_neighbors=n_neighbors,n_components=dim,\
                method='standard').fit_transform(data)
    elif method == 'hessian_LLE':
        embedding = manifold.LocallyLinearEmbedding(n_neighbors=235,n_components=dim,\
                method='hessian',eigen_solver='dense').fit_transform(data)
    elif method == 'ltsa_LLE':
        embedding = manifold.LocallyLinearEmbedding(n_neighbors=n_neighbors, n_components=dim,\
                method='ltsa',eigen_solver='dense').fit_transform(data)
    elif method == 'modified_LLE':
        embedding = manifold.LocallyLinearEmbedding(n_neighbors=n_neighbors, n_components=dim,\
                method='modified',eigen_solver='dense').fit_transform(data)
    elif method == 'IsoMap':
        embedding = manifold.Isomap(n_neighbors=n_neighbors, n_components=dim)\
            .fit_transform(data)
    elif method == 't-SNE':
        embedding = manifold.TSNE(n_components=dim, init='pca', random_state=0,method='exact')\
                .fit_transform(data)
    elif method == 'MDS':
        embedding = manifold.MDS(n_components=dim, max_iter=100, n_init=1).fit_transform(data)
    elif method == 'Spectral_Embedding':
        embedding = manifold.SpectralEmbedding(n_components=dim,n_neighbors=n_neighbors)\
                .fit_transform(data)
    elif method == 'UMAP':
        embedding = umap.UMAP(n_components=dim,n_neighbors=n_neighbors).fit_transform(data)
    elif method == 'PCA':
        embedding = PCA(n_components=dim,svd_solver= 'auto').fit_transform(data)
    return(embedding)
def read_parallel(n):
    frame= pd.read_csv(n, index_col=0)
    return frame



def single_neighbor(frame_list,kin):
    index_list= list(range(len(frame_list)))
    index_combinations= list(combinations(frame_list,2))
    AJD_Vals=[]
    for d1,d2 in index_combinations:
        #print((d1,d2))
        High_N= neighbors(d1, k=kin)
        Low_N= neighbors(d2, k=kin)
        AJD_Vals.append(get_AJD(High_N, Low_N))
    return AJD_Vals

def mapper(x,dit):
    return dit[x]



#,'ltsa_LLE','standard_LLE','modified_LLE','Spectral_Embedding','IsoMap','MDS','UMAP','t-SNE'

#with open("/home/shamuscooley/Research/manifold_learning/figures/figure_3/data/csv_files/"+src+".csv",'a',newline='')as data_file:
#data_writer= csv.writer(data_file)
#print("Making Columns on file")
#data_writer.writerow(["Latent_Dimension"]+methods)

neighbor_vals= [1]+list(range(5,55,5))
#neighbor_vals = [1,10,20,50,75,100,200,500,750,1000]


exp = input("Please put in name of Experiment Folder: ")
source_data= input("Please put in name of Starting Data: ")
comp_1= input("Please put in name of Comparison 1:  ")
comp_2 =input("Please put in name of Comparison 2: ")
num_trials = int(input("Please put in number of random trials: "))

out_path="/media/timothyhamilton/Seagate Desktop Drive2/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/pipeline_neighbor_comparison_Random_Match_2/"
try:
    os.makedirs(out_path)
except OSError:
    print ("Creation of the directory %s failed" % out_path)
else:
    print ("Successfully created the directory %s" % out_path)

in_path="/media/timothyhamilton/Seagate Desktop Drive2/Tim_Hamilton/Epsilon_Borders/"+exp+"/"
print("Reading Data")
data_path_1= in_path+source_data+"_"+comp_1+".csv"
data_1=frame= pd.read_csv(data_path_1, index_col=0)
data_path_2= in_path+source_data+"_"+comp_2+".csv"
data_2=frame= pd.read_csv(data_path_2, index_col=0)

nvals = [int((i*data_1.shape[0])/100) for i in neighbor_vals]
max_val= max(nvals)
master_neigh= neighbors(data_1.values,k= max_val)
embed_neigh=neighbors(data_2.values,k= max_val)

val_list=np.zeros((num_trials, len(nvals)))
index_list =np.arange(data_1.shape[0])
map_list= np.arange(data_1.shape[0])
for j in range(num_trials):
    print("Trial: "+str(j+1))
    np.random.shuffle(map_list)
    for i,nj in enumerate(nvals):
        print("Caclulating neighborhood: "+str(nj))
        val_list[j,i]= get_AJD_Random(master_neigh[:,:nj],embed_neigh[:,:nj], index_list,map_list)
out_frame= pd.DataFrame(val_list, columns = nvals)

out_frame.to_csv(out_path+comp_1+"_vs_"+comp_2+"_Neighborhood_Random_trials.csv")


print("All Done: "+comp_1+" vs "+ comp_2 +" for "+ exp)
