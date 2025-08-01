
#%% BOILER PLATE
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
import numpy as np
from sklearn.mixture import GaussianMixture
import scipy.stats as ss
from PT_script import wrangle, distances, syndata

date = "20250327"
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.size'] = 12

color_list = ["dimgrey", "royalblue",
            "orchid","green", 
            "goldenrod", "mediumaquamarine"]

cmap = ListedColormap(color_list)
np.random.seed(50)

#%%
files = ["C3-1pot biotin_ORI.hdf5",
      #  "C3-1pot biotin_PTO.hdf5"
        ]

sample = wrangle(files)

#7050 from 1-step Biotin
biotin = sample[sample["sample"] == "C3-1pot biotin"]
raw_roi = biotin[biotin["group"] == 7050]

# Normalize position
raw_roi.x = raw_roi.x - raw_roi.x.mean()
raw_roi.y = raw_roi.y - raw_roi.y.mean()

#%%
renamed_sample = pd.read_csv(f"Steps/{date}_renamed.csv")
refined_sample = pd.read_csv(f"Steps/{date}_refined.csv")
distance_df = pd.read_csv(f"Steps/{date}_distances_grouped.csv")
distance_refined = pd.read_csv(f"Steps/{date}_distances_refined.csv")

#%%
sample_names = [sample_name for sample_name, sample in renamed_sample.groupby("sample")]

#%%
#7050 from 1-step Biotin
biotin = renamed_sample[renamed_sample["sample"] == sample_names[0]]
roi = biotin[biotin["group"] == 7050]

# Add the centroids and lines between them
centroids = []
for _, layer in roi.groupby("layer"):
    centroids.extend([[dock.x.mean(), dock.y.mean()] for _, dock in layer.groupby("dock")])
centroids = np.asanyarray(centroids)
print(centroids[0])


#%%
fig, ax = plt.subplots(1,3, figsize=(14,4))

sns.scatterplot(roi[roi["layer"]=="ORI"], ax=ax[0], x="x", y="y", hue="dock", palette=color_list)
sns.scatterplot(ax=ax[0], x=centroids[:,0][:5], y=centroids[:,1][:5], color="black")
ax[0].set_xlim(-50, 50)
ax[0].set_ylim(-50, 50)
ax[0].set_aspect("equal")

sns.scatterplot(roi[roi["layer"]=="PTO"], ax=ax[1], x="x", y="y", hue="dock", palette=color_list)
sns.scatterplot(ax=ax[1], x=centroids[:,0][5:], y=centroids[:,1][5:], color="black")
ax[1].set_xlim(-50, 50)
ax[1].set_ylim(-50, 50)
ax[1].set_aspect("equal")

#distances(roi)
reference = syndata(std_dev=0.04, n=300)*117
sns.scatterplot(x=reference[:,0], y=reference[:,1] , palette=color_list, ax=ax[2])
sns.scatterplot(x=raw_roi.x, y=raw_roi.y, ax=ax[2])
#sns.scatterplot(ax=ax[1], x=centroids[:,0][5:], y=centroids[:,1][5:], color="black")
ax[2].set_xlim(-50, 50)
ax[2].set_ylim(-50, 50)
ax[2].set_aspect("equal")
plt.savefig("Plots/supfig.svg")


#%% Reference















#%%
biotin = renamed_sample[renamed_sample["sample"] == sample_names[0]]
roi = biotin[biotin["group"] == 7060]
print(roi)

fig, ax = plt.subplots(1,2, figsize=(8,4))
sns.scatterplot(roi[roi["layer"]=="ORI"], ax=ax[0], x="x", y="y", hue="dock", palette=color_list)
ax[0].set_xlim(-50, 50)
ax[0].set_ylim(-50, 50)
sns.scatterplot(roi[roi["layer"]=="PTO"], ax=ax[1], x="x", y="y", hue="dock", palette=color_list)
ax[1].set_xlim(-50, 50)
ax[1].set_ylim(-50, 50)

#%%
biotin = renamed_sample[renamed_sample["sample"] == sample_names[0]]
roi = biotin[biotin["group"] == 7063]
print(roi)

fig, ax = plt.subplots(1,2, figsize=(8,4))
sns.scatterplot(roi[roi["layer"]=="ORI"], ax=ax[0], x="x", y="y", hue="dock", palette=color_list)
ax[0].set_xlim(-50, 50)
ax[0].set_ylim(-50, 50)
sns.scatterplot(roi[roi["layer"]=="PTO"], ax=ax[1], x="x", y="y", hue="dock", palette=color_list)
ax[1].set_xlim(-50, 50)
ax[1].set_ylim(-50, 50)
distances(roi)


#%%
biotin = renamed_sample[renamed_sample["sample"] == sample_names[0]]
roi = biotin[biotin["group"] == 7071]
print(roi)

fig, ax = plt.subplots(1,2, figsize=(8,4))
sns.scatterplot(roi[roi["layer"]=="ORI"], ax=ax[0], x="x", y="y", hue="dock", palette=color_list)
ax[0].set_xlim(-50, 50)
ax[0].set_ylim(-50, 50)
sns.scatterplot(roi[roi["layer"]=="PTO"], ax=ax[1], x="x", y="y", hue="dock", palette=color_list)
ax[1].set_xlim(-50, 50)
ax[1].set_ylim(-50, 50)
distances(roi)

#%%
biotin = renamed_sample[renamed_sample["sample"] == sample_names[0]]
roi = biotin[biotin["group"] == 7082]
print(roi)

fig, ax = plt.subplots(1,2, figsize=(8,4))
sns.scatterplot(roi[roi["layer"]=="ORI"], ax=ax[0], x="x", y="y", hue="dock", palette=color_list)
ax[0].set_xlim(-50, 50)
ax[0].set_ylim(-50, 50)
sns.scatterplot(roi[roi["layer"]=="PTO"], ax=ax[1], x="x", y="y", hue="dock", palette=color_list)
ax[1].set_xlim(-50, 50)
ax[1].set_ylim(-50, 50)






#%%


