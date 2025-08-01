#%%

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
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from sklearn.mixture import GaussianMixture
import matplotlib as mpl

date = "20250327"
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['svg.fonttype'] = 'none'

color_list = ["dimgrey", "royalblue",
            "magenta","green", 
            "goldenrod", "mediumaquamarine"]



cmap = ListedColormap(color_list)
np.random.seed(50)

#%%

pixel_identifier = cluster.AgglomerativeClustering(n_clusters=None,
                                                       metric='euclidean',
                                                       linkage='ward', 
                                                       distance_threshold=200)


raw_rotate = pd.read_csv(f"Steps/{date}_clusters.csv")



#%%

# Plotting the number of clusters for the origamis based on each dataset.
def top_ext_hist(locs):
    samples = locs.groupby("sample")
    fig, ax = plt.subplots()
   # fig, axes = plt.subplots(1, samples.ngroups, figsize=(15,4), layout="tight")
    _dodge = 0.3
    sample_names = ["1-step Biotin", "3x Biotin", "3x Biotion-7T", "2-step Biotin"]
    i = 0
   # for (sample_name, sample), ax in zip(samples, axes):
        

    gradient = np.linspace(0, 1, 11)
    lsc_map = LinearSegmentedColormap.from_list("", ["white","royalblue"])
    colors = [mpl.colors.to_hex(lsc_map(i)) for i in gradient]
    samples = []
    counts = []
    pixel_identifier = cluster.AgglomerativeClustering(n_clusters=None,
                                                       metric='euclidean',
                                                       linkage='ward', 
                                                       distance_threshold=200)


    for name, sample in locs.groupby("sample"):
        for group_n, group in sample.groupby("group"):
            ORI_group = group[group.layer == "ORI"]
            points = np.array([ORI_group.x, ORI_group.y], dtype = 'float64').T  
            clusters = pixel_identifier.fit(points)
            
         #   group["clusters"] = int(clusters.labels_.max())
         #   docks = ORI.clusters.max()
            #docks = PTO.groupby("dock")
            samples.append(name)

            #observed_transfers = 0
            if clusters.n_clusters_ > 0:
                counts.append(clusters.n_clusters_)
            else:
                counts.append(0)

    transferred = pd.DataFrame({"sample":samples, "n":counts})

    fig, ax = plt.subplots(figsize=(10,7))
    sns.histplot(
        data=transferred,
        y="sample", hue="n",
        multiple="fill", stat="percent",
        discrete=True, palette=colors, ax=ax,
    )

    # ANNOTATION
    n_docks = []
    counts = []
    samples = []
    percents = []
    y = 1-0.2
    
    for name, sample in transferred.groupby("sample"):
        total = sample.shape[0]
        curr_frac = 1
        for n_dock, count_df in sample.groupby("n"): # group by how many are observed
            samples.append(name) 
            counts.append(count_df.shape[0]) #number obs for each pattern-number
            n_docks.append(n_dock) #
            
            # The fraction that the given counts make up for the sample
            frac = (count_df.shape[0]/total)
            x = curr_frac - frac
            percent_str = str(np.round((count_df.shape[0]/total)*100, decimals=2))
            percents.append(percent_str)
            ax.annotate(f"{count_df.n[0]}\
                        \n n={count_df.shape[0]}\
                        \n{percent_str}%",
                        (x, y), xycoords='axes fraction')
            
            curr_frac -= frac
        y += -0.25
        
    ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
    #plt.savefig(f"Plots/{date}_topexts_stacked.svg")
top_ext_hist(raw_rotate)
# %%
