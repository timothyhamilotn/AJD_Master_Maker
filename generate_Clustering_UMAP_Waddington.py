import pandas as pd
import numpy as np
from sklearn import manifold
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
import anndata as ad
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
        embedding = PCA(n_components=dim,svd_solver= 'arpack').fit_transform(data)
    return(embedding)

#,'ltsa_LLE','standard_LLE','modified_LLE','Spectral_Embedding','IsoMap','MDS','UMAP','t-SNE'

#with open("/home/shamuscooley/Research/manifold_learning/figures/figure_3/data/csv_files/"+src+".csv",'a',newline='')as data_file:
#data_writer= csv.writer(data_file)
#print("Making Columns on file")
#data_writer.writerow(["Latent_Dimension"]+methods)
exp = input("Please put in name of Experiment Folder: ")
source_data= input("Please put in name of Starting Data: ")
transform= input("Please put in the name of your Transform: ")
out_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/Clustering_Scan_UMAPS/"+source_data+"_"+transform+"/"

try:
    os.makedirs(out_path)
except OSError:
    print("Out_path Failed")
else:
    print("Out_Path Success")
in_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/Clustering_Scan/"+source_data
in_path_2 = "/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"
sc.settings.figdir = out_path
coord_frame = pd.read_csv(in_path_2+source_data+"_UMAP.csv", index_col = 0)
ref_frame = pd.read_csv(in_path_2+source_data+".csv", index_col = 0, usecols = [0,1])
true_val= ref_frame.iloc[:,0].values


adata = ad.AnnData(np.zeros(coord_frame.shape))
adata.obsm["X_umap"]= coord_frame.values
adata.obs["Cell_Lines"]= true_val
label_list = ["Cell_Lines"]
res_frame= pd.read_csv(in_path+"_"+transform+"_Clusterings_Leiden.csv", index_col = 0)
res_list= res_frame.keys().values.tolist()
res_float= [float(r) for r in res_list]
ari_list = [0]*len(res_float)
for i,r in enumerate(res_list):
    clust_list= res_frame.loc[:,r].values.tolist()
    if len(set(clust_list))==2:
        adata.obs[r]= clust_list
        label_list.append(r)
    ari_list[i]= adjusted_rand_score(true_val, clust_list)
sc.pl.umap(adata, layer = "X_umap",color = label_list, save= "_Clustering_Scan.png")
sc.pl.umap(adata, layer = "X_umap",color = label_list, save= "_Clustering_Scan.eps")

new_frame=pd.DataFrame({"Resolution":res_float,"ARI": ari_list})
new_frame.to_csv(out_path+"Clustering_ARI.csv")
headers= new_frame.keys().values.tolist()
fig, ax1 = plt.subplots(nrows=1, ncols=1)
ax1.set_ylim((-0.1,1))
new_frame.plot(x=headers[0],y=headers[1:],ax=ax1)

plt.tight_layout()
plt.savefig(out_path+"Clustering_ARI.png")
plt.savefig(out_path+"Clustering_ARI.eps")
