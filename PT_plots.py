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


date = "20250327"
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.size'] = 12

color_list = ["dimgrey", "royalblue",
            "orchid","green", 
            "goldenrod", "mediumaquamarine"]

cmap = ListedColormap(color_list)
np.random.seed(50)


#%% Data to load

renamed_sample = pd.read_csv(f"Steps/{date}_renamed.csv")
refined_sample = pd.read_csv(f"Steps/{date}_refined.csv")
distance_df = pd.read_csv(f"Steps/{date}_distances_grouped.csv")
distance_refined = pd.read_csv(f"Steps/{date}_distances_refined.csv")

samples = refined_sample.groupby('sample')
for name, sample in refined_sample.groupby("sample"):
    print(sample.shape)
    groups = sample.groupby('group')
    print(f"Sample {name} has {groups.ngroups} groups")


#%% [SI] Mixture model decomposition for refinement

# Plot histogram with decomposition on top
# Make a table with the decomposed parameters

def plot_gmm_ori(distances, date=date):
    """Obtains and plots the 2-component guassian mixture model used for refinement of the rotaional alignment"""

    layer = distances[distances["layer"] == "ORI"]
    exp_names = []
    #section_names = []
    section_names = ["A-B", "A-D", "B-I", "C-B", "D-C", "I-D"]
    p1 = []
    p2 = []
    mean1 = []
    mean2 = []
    var1 = []
    var2 = []

    observations = []

    # Initialize figure
    fig, axes = plt.subplots(4, 6, figsize=(15,10), layout="tight")
    axis = axes.flatten()

    samples = layer.groupby("sample")
    axx = 0
    for exp_name, sample in samples:
        sections = sample.groupby("section")
        axy = 0
        for section_name, section in sections:
            ax = axes[axx, axy]
            gm = GaussianMixture(n_components=2, random_state=203, covariance_type="spherical").fit(section.distance.to_numpy().reshape(-1,1))

            exp_names.append(exp_name)
            #section_names.append(section_name)

            p1.append(gm.weights_[0])
            p2.append(gm.weights_[1])
            mean1.append(gm.means_[0][0])
            mean2.append(gm.means_[1][0])

            var1.append(gm.covariances_[0])
            var2.append(gm.covariances_[1])

            x_range = section.distance.to_numpy().ravel()
            observations.append(len(x_range))

            # Prepare data for plotting
            x_range.sort()
            y_fit = []
            for weight, mean, covar in zip(gm.weights_, gm.means_, gm.covariances_):
                y_fit.append(weight * ss.norm.pdf(x_range, mean, np.sqrt(covar)).ravel())
                ax.plot(x_range, y_fit[-1], ls="dashed", c="black") # Plot the most recently added Prob-function
            print(gm.weights_[0])
            ax.annotate(f"{np.round(gm.weights_[0]*100, 1)}%", (gm.means_[0][0]*0.9, 0.10*gm.weights_[0]), xycoords="data")
            ax.annotate(f"{np.round(gm.weights_[1]*100, 1)}%", (gm.means_[1][0]*1.1, 0.10*gm.weights_[1]), xycoords="data")
            ax.hist(section.distance, bins=50, histtype='stepfilled', density=True, alpha=1, color=color_list[2])
            if axx == 3:
                ax.set_xlabel("Distance (nm)", size=14)
            else:
                ax.set_xlabel(None)
            if axx == 0:
                ax.set_title(f"{section_names[axy]}")
            else:
                ax.set_title(None)

            if axy == 0:
                ax.set_ylabel("Density", size=14)
            else:
                ax.set_ylabel(None)
           
            axy += 1
        axx += 1

    mixture_params = pd.DataFrame({"sample":exp_names,
                                #"section": section_names,
                                "obs": observations,
                                "w1": p1, "w2": p2,
                                "mean1": mean1, "mean2": mean2,
                                "var1": var1, "var2": var2
                                })

    mixture_params.to_excel(f"Steps/{date}_mixture_params_ORI.xlsx", engine="xlsxwriter")
    plt.savefig(f"Plots/{date}_mixture_distributions_ORI_refined.svg")
    print("Mixture models plotted")

plot_gmm_ori(distance_df, date=date)

#%% Fig 3a Stamping efficiency heatmap
lsc_map = LinearSegmentedColormap.from_list("", ["royalblue", "white", "green"])


def make_annot(x):
    val = str(np.round(x, decimals=1))
    return f"{val}% \n"


def make_annot_n(x):
    val = str(x)
    return f"n={val}"

def efficiency_positions(refined_sample):
    samples = refined_sample.groupby('sample')
    res = []
    names = []
    ngroup = []
    for name, sample in samples:
        names.append(name)
        groups = sample.groupby('group')
        group_counter = 0
        docks_list = {"A":0, "B":0, "C":0, "D":0, "I":0, "obs":0}
        for g, group in groups:
            # Filter out the ORI
            group_counter += 1
            docks_list["obs"] += 1
            group = group[group["layer"]=="PTO"]
            docks = group.groupby("dock")
            for d, dock in docks:
                if dock.shape[0] >= 1:
                    docks_list[d] += 1 # Increase counter the right place
            ngroup.append(group_counter)
        res.append(pd.DataFrame(docks_list, index=range(1))) #/group_counter)

    df_wide = pd.concat(res)
    df_wide['sample'] = names
    df_wide['sample'] = df_wide['sample']+"\n n="+df_wide['obs'].map(str)
    df_wide = df_wide.set_index('sample')

    percent = df_wide.iloc[:,0:5].divide(df_wide.obs, axis=0).round(4).multiply(100)
    percent_annot = percent.map(make_annot)

    n_observed =  df_wide.iloc[:,0:5].map(make_annot_n)
    annot = percent_annot + n_observed

    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(percent, vmax=100, vmin=0, annot=annot, fmt="<", linewidths=.5, linecolor="black", ax=ax, cmap=lsc_map)
    plt.title("Transfer efficiency")
    plt.savefig(f"Plots/{date}_efficiency_table_refined.svg")

efficiency_positions(refined_sample)

#%% Fig 3b Distribution of succesful stamps

def efficiency_distributions(refined_sample):
    gradient = np.linspace(0, 1, 6)
    lsc_map = LinearSegmentedColormap.from_list("", ["white","firebrick"])
    colors = [mpl.colors.to_hex(lsc_map(i)) for i in gradient]
    samples = []
    counts = []

    for name, sample in refined_sample.groupby("sample"):
        for group_n, group in sample.groupby("group"):
            PTO = group[group.layer=="PTO"]
            docks = PTO.groupby("dock")
            samples.append(name)

            #observed_transfers = 0
            if docks.ngroups > 0:
                counts.append(docks.ngroups)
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
        for n_dock, count_df in sample.groupby("n"):
            samples.append(name)
            counts.append(count_df.shape[0])
            n_docks.append(n_dock)
            
            # The fraction that the given counts make up for the sample
            frac = (count_df.shape[0]/total)
            x = curr_frac - frac
            percent_str = str(np.round((count_df.shape[0]/total)*100, decimals=2))
            percents.append(percent_str)
            ax.annotate(f"n={count_df.shape[0]} \n{percent_str}%", (x, y), xycoords='axes fraction')
            
            curr_frac -= frac
        y += -0.25
        
    ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
    plt.savefig(f"Plots/{date}_stacked_bar_horisontal_refined_mc.svg")

    stats = pd.DataFrame({"n":counts, "sample":samples, "label":n_docks, "percent":percents})
    stats.to_csv(f"Steps/{date}_transfer_efficiency_stats.csv")

efficiency_distributions(refined_sample)

#%% Fig 4a Ensemble of picks

def ensemble_image(refined_sample):
    lsc_map = "gist_heat"
    samples = refined_sample.groupby('sample')
    oversampling = 2

    fig, axes = plt.subplots(nrows=2, ncols=samples.ngroups, figsize=(20, 10))
    axcol = 0
    axrow = 0

    for name, sample in samples:

        picks = sample.groupby("group")
        n_pick = picks.ngroups # Number of particles making up the ensemble

        layers = sample.groupby('layer')
        ori_flat, pto_flat = None, None
        for l, layer in layers:
            heatmap, xedges, yedges = np.histogram2d(layer.x, layer.y, bins=50*oversampling, 
                                                    range=[[-50, 50], [-50, 50]]) #100 bins
            
            heatmap_norm = heatmap/heatmap.max()
            
            if l=="ORI":
                ori_flat = heatmap_norm.copy().T
                axrow = 0
            else:
                pto_flat = heatmap_norm.copy().T
                axrow = 1

            ax = axes[axrow, axcol]
            px_width = np.abs(xedges[0]-xedges[1])
            sns.heatmap(heatmap_norm.T, annot=False, cbar=True, cmap=lsc_map, ax=ax)
            ax.set_title(f"{name}, {l}, n: {n_pick}")

            scale=mpl.patches.Rectangle((70, 5), 20/px_width, 3, color="white")
            ax.add_patch(scale)
            ax.invert_yaxis()
            ax.axis("equal")
            ax.axis("off")
            
        ori_flat, pto_flat = ori_flat.flatten(), pto_flat.flatten()
        correlation, res = pearsonr(ori_flat, pto_flat, alternative="greater")
        print(name, correlation)
        axcol += 1

    plt.tight_layout()
    plt.savefig(f"Plots/{date}_heatmap_combined_gist_heat_norm.png")
ensemble_image(refined_sample)

#%% Fig 4b t-testing the observed distances pairwise against eachother

def pair_ttest(distance_refined):
    layer_names = []
    section_names = []
    sample_names_i = []
    sample_names_j = []
    pvalues = []

    sections = distance_refined.groupby('section')
    for section_name, section in sections:
        layers = section.groupby("layer")
        for layer_name, layer in layers:
            samples = layer.groupby("sample")

            for sample_name_i, sample_i in samples:
                for sample_name_j, sample_j in samples:

                    if sample_name_i == sample_name_j:
                        continue
                    else:
                        section_names.append(section_name)
                        sample_names_i.append(sample_name_i)
                        sample_names_j.append(sample_name_j)
                        layer_names.append(layer_name)
                        pvalues.append(ss.ttest_ind(sample_i.distance, 
                                                    sample_j.distance).pvalue)
                        
    sigvalues = pd.DataFrame({
        "layer":layer_names,
        "section": section_names,
        "sample_i":sample_names_i,
        "sample_j":sample_names_j,
        "pval": pvalues,
    })

    sigvalues.to_excel(f"Steps/{date}_t_test.xlsx", engine="xlsxwriter")

pair_ttest(distance_refined)

#%% Pair KS-test
def pair_ksest(distance_refined):
    layer_names = []
    section_names = []
    sample_names_i = []
    sample_names_j = []
    pvalues = []

    sections = distance_refined.groupby('section')
    for section_name, section in sections:
        layers = section.groupby("layer")
        for layer_name, layer in layers:
            samples = layer.groupby("sample")

            for sample_name_i, sample_i in samples:
                for sample_name_j, sample_j in samples:

                    if sample_name_i == sample_name_j:
                        continue
                    else:
                        section_names.append(section_name)
                        sample_names_i.append(sample_name_i)
                        sample_names_j.append(sample_name_j)
                        layer_names.append(layer_name)
                        pvalues.append(ss.ks_2samp(sample_i.distance, 
                                                    sample_j.distance).pvalue)
                        
    sigvalues = pd.DataFrame({
        "layer":layer_names,
        "section": section_names,
        "sample_i":sample_names_i,
        "sample_j":sample_names_j,
        "pval": pvalues,
    })

    sigvalues.to_excel(f"Steps/{date}_ks_test.xlsx", engine="xlsxwriter")

pair_ksest(distance_refined)

#%% Pointplot for SE and Mean

def distance_pointplot(distance_refined):
    design_dists = {"AB": 30,
                    "CB": 42,
                    "DC": 40,
                    "AD": 42,
                    "ID": 30,
                    "BI": 25}

    layers = distance_refined.groupby("layer")
    for layer_name, layer in layers:
        sections = layer.groupby("section")
        _dodge = 0.3
        fig, axes = plt.subplots(1, sections.ngroups, figsize=(20,6), layout="tight")


        for (section_name, section), ax in zip(sections, axes):
            sns.pointplot(section, ax=ax, x="sample", y="distance",
            estimator="mean", errorbar="se", capsize=.1, 
            linestyle="none", 
            color="black"
            )          

            # Final aestetics
            ax.vlines(x=[0.5, 1.5, 2.5, 3.5], ymin=0, ymax=50, linestyle="solid", alpha=0.5, color="gray", lw=0.3)
            ax.hlines(y=[design_dists[section_name]], xmin=0-_dodge, xmax=4-_dodge*2, linestyle="-", alpha=1, color="gray", lw=0.3)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
            ax.set_xlabel(None)
            ax.set_ylim(20,50)
            ax.set_ylabel("Distance (nm)")
            ax.set_title(section_name.lower())
        fig.suptitle(f"Mean and sample error of distances, {layer_name}")
        plt.savefig(f"Plots/{date}_mean_se_{layer_name}.svg")

distance_pointplot(distance_refined)

#%% Distance violin-plots
def distance_violinplot(distance_refined):

    design_dists = {"AB": 30,
                    "CB": 42,
                    "DC": 40,
                    "AD": 42,
                    "ID": 30,
                    "BI": 25}

    layers = distance_refined.groupby("layer")
    color = 2

    for layer_name, layer in layers:
        sections = layer.groupby("section")
        _dodge = 0.3
        fig, axes = plt.subplots(1, sections.ngroups, figsize=(15,6), layout="tight")
        for (section_name, section), ax in zip(sections, axes):
            sns.violinplot(section, ax=ax, x="sample", y="distance", color=color_list[color], alpha=0.5)
            ax.hlines(y=[design_dists[section_name]], xmin=0-_dodge, xmax=4-_dodge*2, linestyle="-", alpha=1, color="gray", lw=0.3)
            ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
            ax.set_xlabel(None)
            ax.set_ylim(1,100)
            ax.set_ylabel("Distance (nm)")
            ax.set_title(section_name.lower())
        fig.suptitle(f"Distribution of distances, {layer_name}")
        plt.savefig(f"Plots/{date}_distributions_{layer_name}.svg")
        color += 1

distance_violinplot(distance_refined)
#%%
#%% Distance violin-plots
def split_violinplot(distance_refined):

    design_dists = {"AB": 30,
                    "CB": 42,
                    "DC": 40,
                    "AD": 42,
                    "ID": 30,
                    "BI": 25}

    layers = distance_refined.groupby("layer")
    color = 2
    _dodge = 0.3
    sections = distance_refined.groupby("section")
    fig, axes = plt.subplots(2, sections.ngroups//2, figsize=(12,8), layout="tight")
    section_names = ["A-B", "A-D", "B-I", "C-B", "D-C", "I-D"]
    x = 0
    for (section_name, section), ax in zip(sections, axes.flatten()):

        sns.violinplot(section, ax=ax, x="sample", y="distance", hue="layer", alpha=1, palette=["orchid", "green"], split=True)
        ax.hlines(y=[design_dists[section_name]], xmin=0-_dodge, xmax=4-_dodge*2, linestyle="-", alpha=0.8, color="gray", lw=0.3)
        ax.set_xticklabels(["1-step Biotin", "3x Biotin", "3x Biotin-7T", "2-step Biotin"], rotation=70)
        ax.set_xlabel(None)
        ax.set_ylim(1,100)
        ax.set_ylabel("Distance (nm)")
        legend = ax.legend()
        
        ax.set_title(section_names[x])
        fig.suptitle(f"Distribution of distances")
        plt.savefig(f"Plots/{date}_split_distributions.svg")
        color += 1
        x += 1

split_violinplot(distance_refined)

#%% [3] Fig4c + SI Summary of the best measurements

def summary_stats(distance_refined):

    sample_names = []
    section_names = []
    layer_names = []
    medians = []
    means = []
    sds = []

    for name, sample in distance_refined.groupby('sample'):
        for section_name, section in sample.groupby('section'):
            for layer_name, layer in section.groupby("layer"):
                means.append(layer.distance.mean())
                medians.append(layer.distance.median())
                sds.append(layer.distance.std())
                layer_names.append(layer_name)
                section_names.append(section_name)
                sample_names.append(name)

    res = {"sample":sample_names,
           "section": section_names,
           "layer": layer_names,
           "median": medians,
           "mean": means,
           "stdev": sds}
    return pd.DataFrame(res)

summary_stats(distance_refined).to_excel("Steps/{date}_summary_stats.xlsx", engine="xlsxwriter")




#%%
#%% Pointplot for SE and Mean

def distance_pointplot(distance_refined):
    design_dists = {"AB": 30,
                    "CB": 42,
                    "DC": 40,
                    "AD": 42,
                    "ID": 30,
                    "BI": 25}

    layers = distance_refined.groupby("layer")
    for layer_name, layer in layers:
        samples = layer.groupby("sample")
        _dodge = 0.3
        fig, axes = plt.subplots(1, samples.ngroups, figsize=(15,4), layout="tight")


        for (sample_name, sample), ax in zip(samples, axes):
            deviations = [segment.distance.std() for segment_name, segment in sample.groupby("section")]
            names = [segment_name for segment_name, segment in sample.groupby("section")]
            sns.scatterplot(x=names, y=deviations, ax=ax,
            color="black"
            )          
            ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
            ax.set_xlabel(None)
            if layer_name == "ORI":
                ax.set_ylim(1.5,3.5)
            else:
                ax.set_ylim(5,15)
            ax.set_ylabel("Distance (nm)")
            ax.set_title(sample_name.lower())
        fig.suptitle(f"Mean and sample error of distances, {layer_name}")
        plt.savefig(f"Plots/{date}_mean_sd_{layer_name}.svg")

distance_pointplot(distance_refined)


#%%
# Plot the numerical pto.distance - ori.distance on the Y with sample, section on X
# Scatterplot.

def distance_std_pointplot(distance_refined):
    design_dists = {"AB": 30,
                    "CB": 42,
                    "DC": 40,
                    "AD": 42,
                    "ID": 30,
                    "BI": 25}
    
    layers = distance_refined.groupby("layer")
    for layer_name, layer in layers:
        samples = layer.groupby("sample")
        _dodge = 0.3
        fig, axes = plt.subplots(1, samples.ngroups, figsize=(15,4), layout="tight")


        for (sample_name, sample), ax in zip(samples, axes):
            deviations = [segment.distance.std() for segment_name, segment in sample.groupby("section")]
            names = [segment_name for segment_name, segment in sample.groupby("section")]

            if layer_name == "ORI":
                sns.scatterplot(x=names, y=deviations, ax=ax,
                color="orchid",
                markers="s"
                )          
                ax.set_ylim(1.5,3.5)
            else:
                sns.scatterplot(x=names, y=deviations, ax=ax,
                color="green",
                markers="^"
                ) 
                ax.set_ylim(5,15)

            ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
            ax.set_xlabel(None)
            ax.set_ylabel("Distance (nm)")
            ax.set_title(sample_name.lower())
        fig.suptitle(f"Standard deviation of segments, {layer_name}")
        plt.savefig(f"Plots/{date}_standard_deviations_{layer_name}.svg")

distance_std_pointplot(distance_refined)

#%%

def difference_to_design(distances):
    design_dists = {"AB": 30,
                    "CB": 42,
                    "DC": 40,
                    "AD": 42,
                    "ID": 30,
                    "DI": 30,
                    "BI": 25}
    
    samples = distances.groupby("sample")
    fig, axes = plt.subplots(1, samples.ngroups, figsize=(15,4), layout="tight")
    _dodge = 0.3
    sample_names = ["1-step Biotin", "3x Biotin", "3x Biotion-7T", "2-step Biotin"]
    i = 0
    for (sample_name, sample), ax in zip(samples, axes):
        
        sections_diff = []
        for section_name, section in sample.groupby("section"):
            section["difference"] = section.distance - design_dists[section_name]
            sections_diff.append(section)

        sample = pd.concat(sections_diff)
        section_names = ["A-B", "A-D", "B-I", "C-B", "D-C", "I-D"]
        sns.pointplot(sample,
                        ax=ax, x="section", y="difference", errorbar="se", estimator="mean",
                                  capsize=.3,
                        err_kws={"linewidth":1.5, "color":"black"},
                        markersize=12,
                        linestyles="None",
                        alpha=1,
                        palette=["magenta", "green"],
                        hue="layer",
                        markers=["s", "^"],
                     #   markerfacecolor = 'none',
                        markeredgecolor="black",
                        )
          #  ax.hlines(y=[design_dists[section_name]], xmin=0-_dodge, xmax=4-_dodge*2, linestyle="-", alpha=1, color="gray", lw=0.3)
        ax.hlines(y=[0], color="gray", xmin=0-_dodge, xmax=6-_dodge*2, linestyle="-")
        ax.set_xticklabels(section_names, rotation=70)

         #   ax.set_xlabel(None)
        ax.set_ylim(-6, 10)
        ax.set_ylabel("Distance (nm)")
        ax.set_title(sample_names[i])
        i +=1
            

    fig.suptitle(f"Difference to design")
    plt.savefig(f"Plots/{date}_design_difference_triangle.svg")

difference_to_design(distance_refined)

#%%
def difference_to_design(distances):
    design_dists = {"AB": 30,
                    "CB": 42,
                    "DC": 40,
                    "AD": 42,
                    "ID": 30,
                    "DI": 30,
                    "BI": 25}
    
    sections = distances.groupby("section")
    fig, axes = plt.subplots(1, sections.ngroups, figsize=(20,4), layout="tight")
    _dodge = 0.3


    for (section_name, section), ax in zip(sections, axes):

        samples_diff = []
        for sample_name, sample in section.groupby("sample"):
            sample["difference"] = sample.distance - design_dists[section_name]
            samples_diff.append(sample)

        section = pd.concat(samples_diff)
        ax.hlines(y=[0], xmin=0-_dodge, xmax=4-_dodge*2, linestyle="-", color="gray", lw=1)
        sns.pointplot(section,
                        ax=ax, x="sample", y="difference", errorbar="se", estimator="mean",
                               capsize=.3,
                        err_kws={"linewidth":1.5, "color":"black"},
                        markersize=12,
                        linestyles="None",
                        alpha=1,
                        palette=["magenta", "green"],
                        hue="layer",
                        markers=["s", "^"],
                     #   markerfacecolor = 'none',
                        markeredgecolor="black",
                        )
          #  ax.hlines(y=[design_dists[section_name]], xmin=0-_dodge, xmax=4-_dodge*2, linestyle="-", alpha=1, color="gray", lw=0.3)
        
        ax.set_xticklabels(ax.get_xticklabels(), rotation=70)
        ax.set_xlabel(None)
        ax.set_ylim(-7, 10)
        ax.set_ylabel("Distance (nm)")
        ax.set_title(section_name.lower())
            

    fig.suptitle(f"Difference to design")
    plt.savefig(f"Plots/{date}_design_difference_samples_triangle.svg")

difference_to_design(distance_refined)