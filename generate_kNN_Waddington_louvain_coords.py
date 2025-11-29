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
transf= input("Please put in name of Stage of Pipeline you want to look at ")
res_val= float(input("Please put in the resolution value of "))
out_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/Clustering_Scan/"
fig_dir = "/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/Clustering_Scan/KNN_Graph/"
try:
    os.makedirs(out_path)
except OSError:
    print("Out_path Failed")
else:
    print("Out_Path Success")
try:
    os.makedirs(fig_dir)
except OSError:
    print("Out_path Failed")
else:
    print("Out_Path Success")
sc.settings.figdir = fig_dir
in_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"+source_data+".csv"
in_path_2="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"+source_data+"_"+transf+".csv"
ref_frame = pd.read_csv(in_path, index_col=0,usecols =[0,1])
ref_list = ref_frame.iloc[:,0].values.tolist()
input_frame= pd.read_csv(in_path_2, index_col=0)
adata= ad.AnnData(input_frame.values,obs= input_frame.index.values.tolist(), var= input_frame.keys().values.tolist())
#adata.obs["True_Labels"]= ref_list
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=0)
sc.tl.leiden(adata, resolution =res_val)
sc.tl.draw_graph(adata)
graph_coords= adata.obsm['X_draw_graph_fr']
graph_frame= pd.DataFrame(graph_coords, index= input_frame.index.values.tolist(), columns = ["FR1", "FR2"])
graph_frame.to_csv(out_path+"Graph_Coords.csv")
sc.pl.draw_graph(adata, color = "leiden",edges = True,save= "_"+source_data+"_"+transf+"_knn.svg" )
sc.pl.draw_graph(adata, color = "leiden",edges = True, save= "_"+source_data+"_"+transf+"_knn.png" )
