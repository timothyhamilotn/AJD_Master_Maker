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



#,'ltsa_LLE','standard_LLE','modified_LLE','Spectral_Embedding','IsoMap','MDS','UMAP','t-SNE'

#with open("/home/shamuscooley/Research/manifold_learning/figures/figure_3/data/csv_files/"+src+".csv",'a',newline='')as data_file:
#data_writer= csv.writer(data_file)
#print("Making Columns on file")
#data_writer.writerow(["Latent_Dimension"]+methods)

neighbor_vals= [1]+list(range(5,55,5))
#neighbor_vals = [1,10,20,50,75,100,200,500,750,1000]


exp = input("Please put in name of Experiment Folder: ")
ex2= input("Please put in name of Starting Data: ")
in_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/pipeline_neighbor_comparison/"
out_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/AJD_Results_REDO/"+exp
umap_path = "/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"+ex2+"_UMAP.csv"
umap_data= pd.read_csv(umap_path, index_col = 0, usecols = [0,1])
num_cells =umap_data.shape[0]
path_list= os.listdir(in_path)
label_list= [i[:i.index(".")] for i in path_list if ".csv" in i ]
fig, ax1 = plt.subplots(nrows=1, ncols=1)
ax1.set_ylim((0,1))
ax1.set_ylabel("AJD")
ax1.set_xlabel("Embedding_Dimension")
val_list=[]
#in_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"
for i in range(len(label_list)):
    l= pd.read_csv(in_path+label_list[i]+".csv", index_col=0)
    ax1.plot(l.iloc[:,0].values,l.iloc[:,1].values, label= label_list[i])
    val_list =l.iloc[:,0].values
new_vals=[(2*num_cells-2*i)/(2*num_cells-i) for i in val_list]
ax1.plot(val_list,new_vals, "b--",label= "random overlap")
ax1.legend()
plt.tight_layout()
plt.savefig(out_path+"_pipeline_neighbor_AJD_random.png")
plt.savefig(out_path+"_pipeline_neighbor_AJD_random.eps")


smtpObj = smtplib.SMTP('smtp.gmail.com', 587)
smtpObj.ehlo()
smtpObj.starttls()
smtpObj.login('tmthyhamilton@gmail.com', 'oywshuikmoywubdq')
smtpObj.sendmail('tmthyhamilton@gmail.com','tmthyhamilton@gmail.com',"Subject: Code Done\n\n The "+exp+ " job for the comparison is done: ")
smtpObj.quit()
