#%%[0] BOILER PLATE
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import cluster
from tqdm import tqdm
import numba
from scipy.spatial import distance
from scipy.stats import pearsonr
import scipy.stats as ss
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

date="20250319"
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.size'] = 14

color_list = ["dimgrey", "royalblue",
            "magenta","green", 
            "goldenrod", "mediumaquamarine"]

cmap = ListedColormap(color_list)



#%% []
from scipy import stats

distances = pd.read_csv("Steps/20250319_distances_refined.csv")
distances = pd.read_csv("Steps/20250319_distances_grouped.csv")

import numpy as np
from sklearn.mixture import GaussianMixture
import scipy.stats as ss

    
# %% VIOLIN
sections = distances.groupby("section")

fig, axis = plt.subplots(1,sections.ngroups, figsize=(30,7), layout="tight")
_dodge=0.3

for (name, section), ax in zip(sections, axis):
    # Annotation
    samples = section.groupby('sample')
    ori = np.mean(section[section.layer =="ORI"].distance)
    
           
    sns.violinplot(section, ax=ax, x="sample", y="distance",
                hue="layer",
                #markers=["s","^"], 
                palette=color_list[2:], 
                dodge=_dodge, legend="full",
                alpha=0.5,

                )          
    
    # Final aestetics
    ax.vlines(x=[0.5, 1.5, 2.5, 3.5], ymin=0, ymax=100, linestyle="solid", alpha=0.5, color="gray", lw=0.3)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
    ax.set_xlabel(None)
    ax.set_ylim(15,100)
    ax.set_ylabel("Distance (nm)")
    ax.set_title(name.lower())


#plt.savefig(f"Plots/{date}_vioin_distances_refined.svg")

#%% ###########################################################################
###############################################################################
# Pointplot with mean and SD

fig, axis = plt.subplots(1,sections.ngroups, figsize=(30,7), layout="tight")

designs = [30, 42, 25, 40, 35, 42]
for (name, section), ax, design in zip(sections, axis, designs):
    # Annotation
    samples = section.groupby('sample')
    samplen= -_dodge+0.05
    ori = np.mean(section[section.layer =="ORI"].distance)
  
    
    sns.pointplot(section, ax=ax, x="sample", y="distance",
        hue="layer", estimator="mean", errorbar="sd", capsize=.1,
        linestyle="none", markers=["s","^"], palette=color_list[2:], 
        mec="black", mew=0.5,
        dodge=_dodge)
             
    # Final aestetics
    ax.hlines(y=design, xmin=0, xmax=5, linestyle="-", alpha=0.5, color="black", lw=0.3)
    ax.vlines(x=[0.5, 1.5, 2.5, 3.5], ymin=0, ymax=100, linestyle="solid", alpha=0.5, color="gray", lw=0.3)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
    ax.set_xlabel(None)
    ax.set_ylim(15,100)
    ax.set_ylabel("Distance (nm)")
    ax.set_title(name.lower())

#plt.show()
# plt.savefig(f"Plots/{date}_distances_mean_sd.svg")

#%% ###########################################################################
# Split violin plot
fig = sns.catplot(data=distances, 
            kind="violin", x="sample", y="distance", 
            hue="layer", split=True, 
            col="section", col_wrap=3,
            palette=color_list[2:],
            alpha=0.5)
fig.set_xticklabels(ax.get_xticklabels(), rotation=70)

plt.savefig(f"Plots/{date}_split_violin.svg")

#%%
# For each layer, For each experiment, for each segment
# Plot histogram with decomposition on top
# Make a table with the decomposed parameters

import numpy as np
from sklearn.mixture import GaussianMixture
import scipy.stats as ss

layers = distances.groupby("layer")
for layer_name, layer in layers:
    # Initialize values
    exp_names = []
    section_names = []
    layer_names = []

    p1 = []
    p2 = []
    mean1 = []
    mean2 = []
    var1 = []
    var2 = []

    mean_max = []
    stdev = []
    n_max = []

    observations = []
    # Initialize figure
    fig, axes = plt.subplots(4, 6, figsize=(30,20), layout="tight")
    axis = axes.flatten()

    samples = layer.groupby("sample")
    axx = 0
    for exp_name, sample in samples:
        sections = sample.groupby("section")
        axy = 0
        for section_name, section in sections:
            ax = axes[axx, axy]
            gm = GaussianMixture(n_components=2, random_state=203, covariance_type="spherical").fit(section.distance.to_numpy().reshape(-1,1))
           # print(layer.columns)
            # What is the data still contained in this sub-slice of the data?

            exp_names.append(exp_name)
            section_names.append(section_name)
            layer_names.append(layer_name)

            p1.append(gm.weights_[0])
            p2.append(gm.weights_[1])
            mean1.append(gm.means_[0][0])
            mean2.append(gm.means_[1][0])

            var1.append(gm.covariances_[0])
            var2.append(gm.covariances_[1])

            x_range = section.distance.to_numpy().ravel()
            observations.append(len(x_range))

            if gm.weights_[0] > gm.weights_[1]:
                mean_max.append(gm.means_[0][0])
                stdev.append(np.sqrt(gm.covariances_[0]))
                n_max.append(int(gm.weights_[0]*len(x_range)))
            else:
                mean_max.append(gm.means_[1][0])
                stdev.append(np.sqrt(gm.covariances_[1]))
                n_max.append(int(gm.weights_[1]*len(x_range)))

            x_range.sort()
            y_fit = []
            for weight, mean, covar in zip(gm.weights_, gm.means_, gm.covariances_):
                y_fit.append(weight * ss.norm.pdf(x_range, mean, np.sqrt(covar)).ravel())
                ax.plot(x_range, y_fit[-1], ls="dashed", c="gray") # Plot the most recently added Prob-function
            
            ax.hist(section.distance, bins=50, histtype='stepfilled', density=True, alpha=0.5, color=color_list[3])
            ax.set_xlabel("Distance (nm)")
            ax.set_ylabel("Density")
            ax.set_title(f"{section_name}")
            axy += 1
        axx += 1
    mixture_params = pd.DataFrame({"sample":exp_names,
                                "layer": layer_names,
                                "section": section_names,
                                "obs": observations,
                                "w1": p1, "w2": p2,
                                "mean1": mean1, "mean2": mean2,
                                "var1": var1, "var2": var2,
                                "mean": mean_max,
                                "std": stdev,
                                "n": n_max})
    print(mixture_params)
    mixture_params.to_excel(f"Steps/{date}_mixture_params_{layer_name}.xlsx", engine="xlsxwriter")
    plt.savefig(f"Plots/{date}_mixture_distributions_{layer_name}_refined.svg")



# %%
decomp = pd.concat([pd.read_excel(f"Steps/{date}_mixture_params_ORI.xlsx"),
                   pd.read_excel(f"Steps/{date}_mixture_params_PTO.xlsx")])

# Pointplot for SDEV and Mean
print(decomp.columns)


# Group our dataset with our 'Group' variable
grouped = decomp.groupby('section')
fix, axes = plt.subplots(2, grouped.ngroups, figsize=(30,15), layout="tight")

axx = 0
for section_name, section in grouped:
    
    layers = section.groupby("layer")
    axy = 0
    for layer_name, layer in layers:
        ax = axes[axy, axx]
        ax.errorbar(layer["sample"], layer["mean1"], yerr=np.sqrt(layer["var1"]/(layer["w1"]*layer["obs"])),
                    color="gray",
                    lw=0,
                    elinewidth=2,
                    capsize=4,
                    marker="D")
        ax.errorbar(layer["sample"], layer["mean2"], yerr=np.sqrt(layer["var2"]/(layer["w2"]*layer["obs"])),
                    color="black",
                    lw=0,
                    elinewidth=2,
                    capsize=4,
                    marker="D")
        ax.set_ylim((18,50))
        ax.set_title(f"{layer_name}, {section_name}")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
        axy +=1 

    axx += 1
fig.suptitle("Mean and standard-deviations of distances")
plt.savefig(f"Plots/{date}_ttest.svg")
plt.show()


# %%
import scipy

layer_names = []
section_names = []
sample_names_i = []
sample_names_j = []
pvalues = []

grouped = decomp.groupby('section')
for section_name, section in grouped:
    layers = section.groupby("layer")
    for layer_name, layer in layers:
        samples = layer.groupby("sample")
        for sample_name_i, sample_i in samples:
            for sample_name_j, sample_j in samples:
                if sample_name_i == sample_name_j:
                    continue
                else:
                    mean1, std1, nobs1 = sample_i["mean"].values[0], sample_i["std"].values[0], sample_i["n"].values[0]
                    mean2, std2, nobs2 = sample_j["mean"].values[0], sample_j["std"].values[0], sample_j["n"].values[0]
                    section_names.append(section_name)
                    sample_names_i.append(sample_name_i)
                    sample_names_j.append(sample_name_j)
                    layer_names.append(layer_name)
                    pvalues.append(scipy.stats.ttest_ind_from_stats(mean1, std1, nobs1, 
                                                                    mean2, std2, nobs2).pvalue)
                    
sigvalues = pd.DataFrame({
    "layer":layer_names,
    "section": section_names,
    "sample_i":sample_names_i,
    "sample_j":sample_names_j,
    "pval": pvalues,
})

sigvalues.to_excel(f"Steps/{date}_t_test.xlsx", engine="xlsxwriter")