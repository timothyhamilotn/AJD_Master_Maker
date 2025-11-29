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
t= input("Please put in the number of the first sampling: ")
t_2= input("Please put in the number of the first sampling: ")


in_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/Clustering_Scan/Graph_Coords.csv"
in_path_2= "/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"

fig_dir = "/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/Clustering_Scan/KNN_Graph_Resample/KNN_Graph"

try:
    os.makedirs(fig_dir)
except OSError:
    print("Out_path Failed")
else:
    print("Out_Path Success")
sc.settings.figdir = fig_dir


ref_frame = pd.read_csv(in_path_2+source_data+".csv", index_col=0, usecols= [0,1,2,3])
#print(ref_frame.head())
label_list=ref_frame.index.values.tolist()

index_listp=[str(i) for i in list(range(len(label_list)))]
label_map = dict(zip(label_list, index_listp))
rev_map= dict(zip(index_listp, label_list))

ref_frame = ref_frame.iloc[:,1:]
graph_frame= pd.read_csv(in_path, index_col = 0)
print(graph_frame.head())
graph_frame.index= index_listp
print(graph_frame.head())
adata= ad.AnnData(ref_frame.values,obs= index_listp, var= ref_frame.keys().values.tolist())
print(adata.obs.index.values.tolist())
adata.obsm['X_val']=graph_frame
clustering_1= pd.read_csv(in_path_2+"Resampling_Clusters_"+t+".csv", index_col = 0)
clust_1= [label_map[i] for i in clustering_1.index.values.tolist()]
clustering_2 = pd.read_csv(in_path_2+"Resampling_Clusters_"+t_2+".csv", index_col = 0)
clust_2= [label_map[i] for i in clustering_2.index.values.tolist()]
inter_index= list(set(clust_1)&set(clust_2))
rev_list= [rev_map[i] for i in inter_index]
print(rev_list)
#adata_small=adata[inter_index,:]

fig, ax = plt.subplots(nrows=1, ncols=1)
print(graph_frame.loc[inter_index,"FR1"])
scatt=ax.scatter(
    x=graph_frame.loc[inter_index,"FR1"],#adata_small.obsm['X_val'][:, 0],  # t-SNE dim 1
    y=graph_frame.loc[inter_index,"FR2"],  # t-SNE dim 2
    c=clustering_1.loc[rev_list,"Leiden Clusters"].values.tolist(),  # B cell flag
    s=3,
    linewidth=0,
    cmap="tab10",)
legend1 = ax.legend(*scatt.legend_elements(),
                    loc="lower left", title="Clusters")
ax.add_artist(legend1)
#ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
#plt.tight_layout()
plt.title("Resampling 1")
plt.axis("off")
plt.gca().set_aspect("equal")
plt.savefig(fig_dir+"_"+exp+"_Resampling_"+t+"_knn.png")
plt.savefig(fig_dir+"_"+exp+"_Resampling_"+t+"_knn.svg")
fig.clear()

fig, ax = plt.subplots(nrows=1, ncols=1)
scatt=ax.scatter(
    x=graph_frame.loc[inter_index,"FR1"],  # t-SNE dim 1
    y=graph_frame.loc[inter_index,"FR2"],  # t-SNE dim 2
    c=clustering_2.loc[rev_list,"Leiden Clusters"].values.tolist(),  # B cell flag
    s=3,
    linewidth=0,
    cmap="tab10",)
legend1 = ax.legend(*scatt.legend_elements(),
                    loc="lower left", title="Clusters")
ax.add_artist(legend1)
#ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
#plt.tight_layout()
plt.title("Resampling 2")
plt.axis("off")
plt.gca().set_aspect("equal")
plt.savefig(fig_dir+"_"+exp+"_Resampling_"+t_2+"_knn.png")
plt.savefig(fig_dir+"_"+exp+"_Resampling_"+t_2+"_knn.svg")
fig.clear()





# print(clustering_1.loc[rev_list,"Leiden Clusters"].values.tolist())
# #adata.obs["Resampling_1"]= pd.Series(clustering_1.loc[inter_index,"Leiden Clusters"].values.tolist(), index= inter_index)
# adata.obs["Resampling_1"]=clustering_1.loc[rev_list,"Leiden Clusters"].values.tolist()
# #adata.obs["Resampling_2"]= pd.Series(clustering_2.loc[inter_index,"Leiden Clusters"].values.tolist(), index= inter_index)
# adata.obs["Resampling_2"]=clustering_2.loc[rev_list,"Leiden Clusters"].values.tolist()
# sc.pl.embedding(adata, basis ='X_draw_graph_fr',color = "Resampling_1", save= "_"+exp+"_Resampling_"+t+"_knn.svg")
# sc.pl.embedding(adata, basis ='X_draw_graph_fr',color = "Resampling_1", save= "_"+exp+"_Resampling_"+t+"_knn.png")
# sc.pl.embedding(adata, basis ='X_draw_graph_fr',color = "Resampling_2", save= "_"+exp+"_Resampling_"+t_2+"_knn.svg")
# sc.pl.embedding(adata, basis ='X_draw_graph_fr',color = "Resampling_1", save= "_"+exp+"_Resampling_"+t_2+"_knn.png")
print(adjusted_rand_score(clustering_1.loc[rev_list,"Leiden Clusters"],clustering_2.loc[rev_list,"Leiden Clusters"]))
#adata.obs["True_Labels"]= ref_list
