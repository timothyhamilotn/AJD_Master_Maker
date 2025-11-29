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
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree',n_jobs =-1).fit(data)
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

#with open("/home/shamuscooley/Research/manifold_learning/figures/figure_3/data/csv_files/"+src+".csv",'a',newline='')as data_file:
#data_writer= csv.writer(data_file)
#print("Making Columns on file")
#data_writer.writerow(["Latent_Dimension"]+methods)
exp = input("Please put in name of Experiment Folder: ")
source_data= input("Please put in name of Starting Data: ")

out_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/"

try:
    os.makedirs(out_path)
except OSError:
    print("Out_path Failed")
else:
    print("Out_Path Success")

in_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"
ref_path = in_path +source_data+"_Transformed.csv"
ref_path_2 =in_path +source_data+"_Raw.csv"
ref_data= pd.read_csv(ref_path, index_col =0)
ref_data_2= pd.read_csv(ref_path_2, index_col =0)
ref_neigh= neighbors(ref_data.values,k=20)
ref_neigh_2= neighbors(ref_data_2.values,k=20)

max_dims = min(ref_data.shape)
dim_list= list(range(1,max_dims,50))+[max_dims]
AJD_list= [0]*len(dim_list)
AJD_2_list = [0]*len(dim_list)
print(len(dim_list))
for i,d in enumerate(dim_list):
    print("Dim: "+str(d)+ " of "+str(max_dims))
    pca_data= PCA(n_components=d).fit_transform(ref_data.values)
    pca_neigh= neighbors(pca_data,k=20)
    AJD_list[i]=get_AJD(ref_neigh,pca_neigh)
    AJD_2_list[i]= get_AJD(ref_neigh_2,pca_neigh)


new_frame= pd.DataFrame({"Dimension":dim_list,"Transformed vs PCA ":AJD_list, "Full vs PCA": AJD_2_list})

new_frame.to_csv(out_path+exp+"_Transformed-Full_vs_PCA_AJD_Embed.csv")
headers= new_frame.keys().values.tolist()
fig, ax1 = plt.subplots(nrows=1, ncols=1)
ax1.set_ylim((-0.1,1))
new_frame.plot(x=headers[0],y=headers[1],ax=ax1)
ax1.set_ylabel("AJD")
ax1.set_xlabel("PCA Embedding Dimension")
plt.tight_layout()
plt.savefig(out_path+exp+"_Transformed_vs_PCA_AJD_Embed.eps")
plt.savefig(out_path+exp+"_Transformed_vs_PCA_AJD_Embed.png")

fig2, ax2 = plt.subplots(nrows=1, ncols=1)
ax2.set_ylim((-0.1,1))
new_frame.plot(x=headers[0],y=headers[2],ax=ax2)
ax2.set_ylabel("AJD")
ax2.set_xlabel("PCA Embedding Dimension")
plt.tight_layout()
plt.savefig(out_path+exp+"_Full_vs_PCA_AJD_Embed.eps")
plt.savefig(out_path+exp+"_Full_vs_PCA_AJD_Embed.png")
