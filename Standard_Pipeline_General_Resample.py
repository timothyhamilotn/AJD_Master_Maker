import numpy as np
import pandas as pd
import scanpy as sc
from kneed import KneeLocator as kl
import os
import anndata as ad


exp = input("Please put in name of Experiment Folder: ")
source_data= input("Please put in name of Starting Data: ")
res_val = float(input("Please put in the resolution value: "))
app= input("Please put in the appending term")


out_path="/media/timothyhamilton/Seagate Desktop Drive/Tim_Hamilton/Epsilon_Borders/"+exp+"/"

try:
    os.makedirs(out_path+"scanpy_figures")
except OSError:
    print ("Creation of the directory %s failed" % out_path+"/scanpy_figures")
else:
    print ("Successfully created the directory %s" % out_path+"/scanpy_figures")
try:
    os.makedirs(out_path+"AJD_Results")
except OSError:
    print ("Creation of the directory %s failed" % out_path+"/scanpy_figures")
else:
    print ("Successfully created the directory %s" % out_path+"/scanpy_figures")

sc.settings.verbosity = 3
sc.logging.print_header()
sc.settings.set_figure_params(dpi=80, facecolor='white')
sc.settings.autoshow=False

figure_path=out_path+"/scanpy_figures"
sc.settings.figdir = figure_path


input_frame= pd.read_csv(out_path+source_data+".csv", index_col = 0)
input_frame= input_frame.sample(frac=0.99,axis = 0)
print(input_frame.head())
input_frame= input_frame.iloc[:,1:]
#copy_frame = input_frame.copy(deep=True)

#copy_frame.to_csv(out_path+source_data+"_Raw.csv")
adata= ad.AnnData(input_frame.values,obs= input_frame.index.values.tolist(), var= input_frame.keys().values.tolist())


sc.pp.normalize_total(adata, target_sum=1e4)
#capt_array= np.copy(adata.X)

sc.pp.log1p(adata)
#capt_array_2=np.copy(adata.X)

sc.pp.highly_variable_genes(adata, n_top_genes=2000)
#high_gene_list=adata.var.highly_variable
#gene_list= input_frame.keys().values
#igh_vals= gene_list[high_gene_list]
#nf_frame = copy_frame.loc[:,high_vals]
#nf_frame.to_csv(out_path+source_data+"_HVG.csv")

#g_frame= pd.DataFrame(capt_array, index =adata.obs_names.values.tolist(),columns=gene_list)
#ng_frame=ng_frame.loc[:,high_vals]
#ng_frame.to_csv(out_path+source_data+"_HVG_CPM.csv")
#ng_frame= pd.DataFrame(capt_array_2, index =adata.obs_names.values.tolist(), columns = gene_list)
#ng_frame=ng_frame.loc[:,high_vals]
#ng_frame.to_csv(out_path+source_data+"_HVG_CPM_Log.csv")

adata.raw = adata
adata = adata[:, adata.var.highly_variable]
pos_comps= min(adata.shape)



sc.pp.scale(adata, max_value=10)
#nf_frame= pd.DataFrame(adata.X, index =adata.obs_names.values.tolist(), columns = adata.var_names.values.tolist())
#nf_frame.to_csv(out_path+source_data+"_Transformed.csv")
#Save stuff to data.
sc.tl.pca(adata, svd_solver='arpack',n_comps = pos_comps-1)
sc.pl.pca_variance_ratio(adata, log=True, save= "_elbow_plot.png")

explained_variance= list(adata.uns['pca']['variance_ratio'])

pcs = list(range(1,pos_comps))
klm = kl(pcs, explained_variance, S=1.0, curve='convex', direction='decreasing')
pcs_used = klm.knee



sc.tl.pca(adata, svd_solver='arpack',n_comps =pcs_used)

col_list= [i for i in range(1, pcs_used+1)]
#nf_frame= pd.DataFrame(adata.obsm['X_pca'], index =adata.obs_names.values.tolist(), columns = col_list)
#nf_frame.to_csv(out_path+source_data+"_PCA.csv")
#w=open(out_path+"/pca_info.txt", "w")
#w.write("The number of PCs is " + str(pcs_used) + "\n")
#w.close()

sc.pp.neighbors(adata, n_neighbors=15, n_pcs=pcs_used)
sc.tl.leiden(adata,resolution=res_val)
clust_vals =adata.obs["leiden"].values.tolist()
clust_frame = pd.DataFrame({"Leiden Clusters": clust_vals}, index= input_frame.index.values.tolist())
clust_frame.to_csv(out_path+"Resampling_Clusters_"+app+".csv")



#sc.tl.paga(adata)
#sc.pl.paga(adata, save= "_PAGA_Rep.png")
#sc.tl.umap(adata, init_pos='paga')
#sc.pl.umap(adata, save= "_UMAP_Rep.png")
#nf_frame= pd.DataFrame(adata.obsm['X_umap'], index =adata.obs_names.values.tolist(), columns = ["UMAP_1","UMAP2"])
#nf_frame.to_csv(out_path+source_data+"_UMAP.csv")
