library(scDesign3)
library(DuoClustering2018)
library(data.table)
library(SingleCellExperiment)
library(ggplot2)
library(scran)
library(tidyverse)

sce <- get("sce_filteredExpr10_Zhengmix4eq")(metadata = FALSE)
colData(sce)$cell_type = as.factor(colData(sce)$phenoid)
ngene <- 20
logcounts(sce) <- log1p(counts(sce))
temp_sce <- modelGeneVar(sce)
chosen <- getTopHVGs(temp_sce, n = ngene)
sce <- sce[chosen,]
set.seed(123)
example_simu <- scdesign3(
    sce = sce,
    assay_use = "counts",
    celltype = "cell_type",
    pseudotime = NULL,
    spatial = NULL,
    other_covariates = NULL,
    mu_formula = "cell_type",
    sigma_formula = "cell_type",
    family_use = "nb",
    n_cores = 2,
    usebam = FALSE,
    corr_formula = "cell_type",
    copula = "gaussian",
    DT = TRUE,
    pseudo_obs = FALSE,
    return_model = FALSE,
    nonzerovar = FALSE,
    ncell = 1000)
cb <- example_simu$new_count
count_mat <- as.matrix(t(cb
))
pad_mat <- matrix(0,1000,80)
out_mat<- cbind(count_mat,pad_mat)
out_frame<-as.data.frame(out_mat)
fwrite(out_frame,file="scDesign3.csv",row.names=TRUE)
