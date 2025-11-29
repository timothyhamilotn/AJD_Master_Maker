import pandas as pd
import numpy as np
import numpy.random as random
from sklearn import manifold
from sklearn.datasets import make_s_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt





# read the data from 10x .mtx:
def neighbors(data, k=20):
    # for a given dataset, finds the k nearest neighbors for each point
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(data)
    distances, indices = nbrs.kneighbors()
    return indices
def radius_neighbors(data,rad):
    nbrs =  NearestNeighbors( algorithm='ball_tree').fit(data)
    dist, indices = nbrs.radius_neighbors(radius= rad, sort_results= True)
    return indices
def max_radius_used(data):
    dis_mat= pairwise_distances(data)
    return  dis_mat

def radius_neighbors_precomp(dist_mat,rad):
    nbrs =  NearestNeighbors(metric= 'precomputed').fit(dist_mat)
    dist, indices = nbrs.radius_neighbors(radius= rad, sort_results= True)
    return indices


def jaccard(A,B):
    # for two sets A and B, finds the Jaccard distance J between A and B
    A = set(A)
    B = set(B)
    union = list(A|B)
    intersection = list(A & B)
    J = ((len(union) - len(intersection))/(len(union)))
    return(J)
def equalizer(A):
    for i in range(A.shape[1]):
        if np.mean(A[:,i])>=1.0:
            A[:,i]/=np.mean(A[:,i])
    return A
def find_AJD(nA,nB,k=20):
    avg_val=0
    for i in range(nA.shape[0]):
        avg_val+= jaccard(nA[i,:],nB[i,:])
    avg_val= avg_val/nA.shape[0]
    return avg_val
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
def read_parallel(n):
    frame= pd.read_csv(n, index_col=0)
    return frame


full_set= hypershape(shape= "Sphere",n_dimensions=3,n_samples=1000,k_space=3,section=False,offset=0,\
    offset_dimension=0,noise=False,noise_amplitude=.01,comb_noise=False).values
full_col = full_set[:,2]
high_D =neighbors(full_set,k=20)
fig= plt.figure(figsize= (8,8))
fig.suptitle("S-curve Schematic")
ax= fig.add_subplot(121, projection = "3d")
ax.set_title("Original Data")
ax.scatter(full_set[:,0],full_set[:,1], full_set[:,2] ,c= full_col,cmap=plt.cm.rainbow)
ax.azim = -60
ax.dist = 10
ax.elev = 0
embed = NDR(full_set, dim=2,method = 't-SNE')
e_n= neighbors(embed, k =20)
ajd = round(find_AJD(high_D, e_n),2)
ax2 = fig.add_subplot(122)
ax2.set_box_aspect(1)
ax2.set_title("2D embedding, AJD = "+ str(ajd))
ax2.scatter(embed[:,0],embed[:,1],c= full_col,cmap=plt.cm.rainbow)
plt.tight_layout()
plt.savefig("/media/timothyhamilton/Seagate Desktop Drive2/Tim_Hamilton/AJD_Simulations/Sphere_schema_rainbow.png")
plt.savefig("/media/timothyhamilton/Seagate Desktop Drive2/Tim_Hamilton/AJD_Simulations/Sphere_schema_rainbow.eps")





#adata = ad.AnnData(adj_data_matrix, obs=cell_ids_frame, var=gene_frame





    ### Write the result to .csv



### if you want to read a loom file:
# adata = sc.read_loom(filename)

# Do a nearest neighbor search:
