import pandas as pd
import numpy as np
from sklearn import manifold
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import umap
import random
import os
import sys
import csv

def neighbors(data, k=20):
    # for a given dataset, finds the k nearest neighbors for each point
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree',n_jobs= -1).fit(data)
    distances, indices = nbrs.kneighbors()
    return indices
def neighbors_metric(data, dist_mat , k = 20):
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree',metric = dist_mat,n_jobs= -1).fit(data)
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

def hypershape(shape= "Sphere",n_dimensions=5,n_samples=1000,k_space=20,section=False,offset=0,\
    offset_dimension=0,noise=False,noise_amplitude=.01,comb_noise=False):
    random.seed()
    data = np.zeros((n_samples,k_space))
    i = 0
    while i < n_samples:
        j = 0
        while j < n_dimensions:# actually seeding Values
            if section == True:
                a = random.random()
            else:
                a = np.random.normal(0,1)#random.uniform(-1,1)
            data[i,j]=a
            j += 1
        norm = np.linalg.norm(data[i])
        if shape == "Sphere":
            if noise == False:# making each vector into sphere
                data[i] = data[i]/norm
            if noise==True:
                noise_term = (np.random.normal(0,1) * noise_amplitude)
                #print(noise_term)
                data[i] = (data[i]/norm) + noise_term
        elif shape == "Cloud":
            if noise==True:
                noise_term = (np.random.normal(0,1) * noise_amplitude)
                #print(noise_term)
                data[i] = (data[i]) + noise_term

        i += 1
    if comb_noise == True:
        for num in range(0, n_samples):
            for zero_dim in range(n_dimensions, k_space):
                data[num,zero_dim]= (np.random.normal(0,1) * noise_amplitude)
    j = offset_dimension
    if offset != 0:
        i = 0
        while i < n_samples:
            data[i,j] = offset
            i += 1
    data= pd.DataFrame(data)
    # print(data)
    return data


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

#,'ltsa_LLE','standard_LLE','modified_LLE','Spectral_Embedding','IsoMap','MDS','UMAP','t-SNE'
method = input("NDR technique: ")
#with open("/home/shamuscooley/Research/manifold_learning/figures/figure_3/data/csv_files/"+src+".csv",'a',newline='')as data_file:
#data_writer= csv.writer(data_file)
#print("Making Columns on file")
#data_writer.writerow(["Latent_Dimension"]+methods)
out_path= "/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/AJD_Simulations/Dist_Met/"+method

data= hypershape(n_dimensions=20,k_space=100,n_samples=1000)
dist_met= ["manhattan", "euclidean", "hamming", 'chebyshev']
high_D_list= [neighbors_metric(data,dist_mat = m,k=20) for m in dist_met]
dim_list= list(range(2,101,1))
holder= np.empty((len(dim_list), len(dist_met)+1 ))
for i,d in enumerate(dim_list):
    holder[i,0]=d
    print(i)
    low_dim = NDR(data,method,d)
    for j,m in enumerate(dist_met):
        print(m)
        low_D= neighbors_metric(low_dim,dist_mat=m,k=20)
        holder[i,j+1]= get_AJD(high_D_list[j],low_D)
new_frame=pd.DataFrame(holder,columns = ["Embedding_Dimension"]+dist_met)
new_frame.to_csv(out_path+"results_20_100.csv")
headers= new_frame.keys().values.tolist()
fig, ax = plt.subplots(nrows=1, ncols=1)
ax.set_ylim((-0.1,1))
new_frame.plot(x=headers[0],y=headers[1:])

plt.tight_layout()
plt.savefig(out_path+"results_20_100.png")
plt.savefig(out_path+"results_20_100.eps")
