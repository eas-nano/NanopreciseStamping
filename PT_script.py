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

from multiprocessing import Process, Pool
from multiprocessing import Process, freeze_support
import multiprocessing
from multiprocessing import Process
import threading

class ThreadRunner(threading.Thread):
    """ This class represents a single instance of a running thread"""
    def __init__(self, name):
        threading.Thread.__init__(self)
        self.name = name
    def run(self):
        print(self.name,'\n')

class ProcessRunner:
    """ This class represents a single instance of a running process """
    def runp(self, pid, numThreads):
        mythreads = []
        for tid in range(numThreads):
            name = "Proc-"+str(pid)+"-Thread-"+str(tid)
            th = ThreadRunner(name)
            mythreads.append(th) 
        for i in mythreads:
            i.start()
        for i in mythreads:
            i.join()

class ParallelExtractor:    
    def runInParallel(self, numProcesses, numThreads):
        myprocs = []
        prunner = ProcessRunner()
        for pid in range(numProcesses):
            pr = Process(target=prunner.runp, args=(pid, numThreads)) 
            myprocs.append(pr) 
#        if __name__ == 'parallelTestModule':    #This didnt work
#        if __name__ == '__main__':              #This obviously doesnt work
#        multiprocessing.freeze_support()        #added after seeing error to no avail
        for i in myprocs:
            i.start()

        for i in myprocs:
            i.join()

#%%[1] DEFINING FUNCTIONS


def load_locs(path):
    """PICASSO
    Read the picasso-sr generated localizations
    """
    with h5py.File(path, "r") as locs_file:
        locs = locs_file['locs'][...] # Load the dataset
    locs = np.rec.array( #Format the dataset
    locs, dtype=locs.dtype)
    locs_pd = pd.DataFrame(locs)
    return locs_pd


def wrangle(files):
    """EAS
    Use filename patterns to load data into DataFrames
    """
    df_list = list()
    j=0
    for file in files:
        df = load_locs("Data/Picks/"+file)
        # Conversion to nanometres
        df["x"] = df["x"]*117
        df["y"] = df["y"]*117
        df["sample"] = [files[j].split("_")[0] for i in range(len(df))]
        df["layer"] = [files[j].split("/")[-1][-8:-5] for i in range(len(df))]
        df_list.append(df)
        j+=1
    return pd.concat(df_list)


def stratified_sample(df, n_groups):
    """EAS
    function to create a subset of the data for data inspection and parameter tuning
    """
    unique_groups = df['group'].unique()
    if len(unique_groups) < n_groups:
        raise ValueError("Not enough unique groups to sample from")
    sampled_group_names = df['group'].drop_duplicates().sample(n=n_groups)
    sampled_groups = df[df['group'].isin(sampled_group_names)]
    return sampled_groups


#%%[2] ROTATION FUNCTIONS

def rotate(x_original, y_original, angledeg):
    """PICASSO"""
    angle = ((2*3.14)/360)*angledeg
    # Radians rotation of the data around 0,0
    x_rot = np.cos(angle) * x_original - np.sin(angle) * y_original
    y_rot = np.sin(angle) * x_original + np.cos(angle) * y_original
    return x_rot-x_rot.mean(), y_rot-y_rot.mean()

def syndata(std_dev, n, seed=42):
    """EAS
    Creation of synthetic data to align the data to"""
    np.random.seed(seed)
    positions = [
        # Bottom adjusted
        (-0.09, 0.15), # Upper left
        (-0.18, -0.18), # Lower left
        (0, 0.0), # Center
        (0.09, 0.15), # Upper right
        (0.18, -0.18)] # Lower right
    
    data = []
    # Making the points based on a bivariate gaussian
    for (x_mean, y_mean) in positions:
        x_gaussian = np.random.normal(loc=x_mean, scale=std_dev, size=n)
        y_gaussian = np.random.normal(loc=y_mean, scale=std_dev, size=n)
        points = np.column_stack((x_gaussian, y_gaussian))
        data.append(points)
    syndata = np.vstack(data)
    return syndata

def xcorrsyn(x, y, bins, syn_data):
    """based on xcorr from PICASSO
    calculate cross correlation to the synthetic data"""
    
    img2, xedges, yedges = np.histogram2d(syn_data[:, 0]-np.mean(syn_data[:,0]), syn_data[:, 1]-np.mean(syn_data[:, 1]), bins=bins)
    img1, xedges, yedges = np.histogram2d(x-x.mean(), y-y.mean(), bins=bins)
    
    F_image = np.fft.fft2(img1)
    CF_image_avg = np.conj(np.fft.fft2(img2))
    
    xcorr = np.fft.fftshift(np.real(np.fft.ifft2((F_image * CF_image_avg))))
    y_max, x_max = np.unravel_index(xcorr.argmax(), xcorr.shape)
    xcorr[0].argmax()
    return xcorr[y_max, x_max]


def pcorrsyn(x, y, bins, syn_data):
    """EAS based on PICASSO
    Get the Pearson correlation coefficient between two images."""
    reference_img, xedges, yedges = np.histogram2d(syn_data[:, 0] - np.mean(syn_data[:, 0]), 
                                        syn_data[:, 1] - np.mean(syn_data[:, 1]), 
                                        bins=bins)
    img, xedges, yedges = np.histogram2d(x - np.mean(x), 
                                        y - np.mean(y), 
                                        bins=bins)

    img_flat, reference_flat = img.flatten(), reference_img.flatten()
    correlation, _ = pearsonr(img_flat, reference_flat)
    return correlation


def corr_angle(x, y, ang_res, bin_res, syndata):
    """PICASSO
    takes x and y from a pick
    returns optimum angle of rotation
    Select the "angular resolution" by altering the step-size of rotation
    """
    corr = []
    angles = [i for i in range(0, 361, ang_res)]
    
    for angle in angles:
        xr, yr = rotate(x, y, angle)
        corr.append(pcorrsyn(xr, yr, bin_res, syndata))
    
    xcorr = np.asarray([corr, angles])
    y_max, x_max = np.unravel_index(xcorr[0].argmax(), xcorr.shape)
    return angles[x_max]


@numba.jit(forceobj=True)
def align(locs, ang_res=20, bin_res=100, std_dev=0.05, n=500):
    """EAS
    Note: the align function does not discriminate based on sample, 
    it just discriminates based on group number.
    For that reason, it should be performed on sample-basis for saving data"""
    tmp = locs.copy()
    group_idx = np.unique(tmp.group)
    result = []

    _syndata = syndata(std_dev, n) # Generating the synthetic data
    pixel_identifier = cluster.AgglomerativeClustering(n_clusters=None,
                                                       metric='euclidean',
                                                       linkage='ward', 
                                                       distance_threshold=200)
    
    for idx in tqdm(group_idx):
        if idx < 200000: # Only do the first 1000 for testing purposes
            group = tmp[tmp.group == idx].copy() # Copy in order to remove warnings about overwriting
            ORI_group = group[group.layer == "ORI"]

            # Determination of the angle, that must be applied to get the best xcorr
            # between the ORI and the SYN data and rotating the layers
            angle = corr_angle(ORI_group.x, ORI_group.y, ang_res, bin_res, _syndata)
            group.x, group.y = rotate(group.x, group.y, angle) 
            
            # Validation after rotation:
            ORI_group = group[group.layer == "ORI"]
            points = np.array([ORI_group.x, ORI_group.y], dtype = 'float64').T  
            clusters = pixel_identifier.fit(points)
            
            # The origami and synthetic data should overlay sufficiently with the synthethic data.
            # If 5 clusters are present, ie, overlay beteen ORI and SYN,
            # append the pick-df to the result-list
            
            # Version 2: filter is now a separate function and instead we count how many clusters are
            # from the origami 
            # points = np.concatenate([points, _syndata*117]) #*117 Remember to scale the synthetic data
            # clusters = pixel_identifier.fit(points)
            #if clusters.labels_ >= 0:
            group["clusters"] = int(clusters.labels_.max())
            result.append(group)
        else:
            break
    return pd.concat(result)


def filter_ori(locs, std_dev, n):
    """EAS
    Note: the align function does not discriminate based on sample, 
    it just discriminates based on group number.
    For that reason, it should be performed on sample-basis for saving data"""
    tmp = locs.copy()
    group_idx = np.unique(tmp.group)
    result = []

    _syndata = syndata(std_dev, n) # Generating the synthetic data
    pixel_identifier = cluster.AgglomerativeClustering(n_clusters=None, 
                                                       metric='euclidean', 
                                                       linkage='ward', 
                                                       distance_threshold=200)
    
    for idx in tqdm(group_idx):
        if idx < 200000: # Only do the first 1000 for testing purposes
            group = tmp[tmp.group == idx].copy() # Copy in order to remove warnings about overwriting
            ORI_group = group[group.layer == "ORI"]

            # Validation after rotation:
            points = np.array([ORI_group.x, ORI_group.y], dtype = 'float64').T  
            points = np.concatenate([points, _syndata*117]) #*117 Remember to scale the synthetic data
            clusters = pixel_identifier.fit(points)
            
            # The origami and synthetic data should overlay sufficiently with the synthethic data.
            # If 5 clusters are present, ie, overlay beteen ORI and SYN,
            # append the pick-df to the result-list
            if clusters.labels_.max() == 4:
                result.append(group) 
        else:
            break
    return pd.concat(result)

def rename_docks(locs, n=10):
    """EAS
    Assign the locs to the nearest SYN-datapoint after rotation"""

    result = list()
    pixel_identifier = cluster.AgglomerativeClustering(n_clusters=None, 
                                                       metric='euclidean', 
                                                       linkage='ward', 
                                                       distance_threshold=80)
    # The distance threshold is more strict to accomodate the PTOs
    # but all are then assigned to the closest ref anyway
    _syndata = syndata(0.025, n) # Making a very small sample of syn-data to inflate counts temporarily
    adjustment = 140 # To make the postions fit the nanometer scale
                    # 117 for 1:1, but can be more extreme by setting it higher
                    # 140 in this case
    
    for name, sample in locs.groupby('sample'):
        for l, layer in sample.groupby('layer'):
            for g, group in layer.groupby('group'):
                points = np.array([group.x, group.y], dtype = 'float64').T
                # Inflate data for naming
                points = np.concatenate([points, _syndata*117])
                
                clusters = pixel_identifier.fit(points)
                group['dock'] = clusters.labels_[:-5*n]
                
                docks = group.groupby('dock')
                for d, dock in docks:
                    cx, cy = np.mean(dock.x), np.mean(dock.y)
                    
                    references= np.asarray([
                                            [-0.09, 0.15], # Upper left
                                            [-0.2, -0.21], # Lower left
                                            [0, 0.0], # Center
                                            [0.09, 0.15], # Upper right
                                            [0.2, -0.21]])*adjustment # Lower right) 

                    coordinates = np.array([[cy, cx]])
                    distances = distance.cdist(coordinates, references, 'euclidean')
                    closest_references = np.argmin(distances, axis=1)
                    
                    dock_dict = {0:"C", 1:"D", 2:"I", 3:"B", 4:"A"}
                    dock['dock'] = dock_dict[closest_references[0]]
                    result.append(dock) 
    res = pd.concat(result)

    # Filter for observations for each dock after assignment
    refined = []
    for name, sample in res.groupby("sample"):
        for n_group, group in sample.groupby("group"):
            for n_layer, layer in group.groupby("layer"):
                tmp = layer.groupby('dock').filter(lambda x: len(x) >= 10)
                refined.append(tmp)
    return pd.concat(refined)



def distances(locs):
    """Calculates distances between classified docking sites"""
    names = []
    distances = []
    layername = []
    section = []
    group_number = []

    samples = locs.groupby('sample')
    for name, sample in samples:
        layers = sample.groupby('layer')
        for l, layer in layers:
            
            groups = layer.groupby('group') #pick
            for g, group in groups: #For each pick, extract the docks
                try:
                    # Get them dists
                    a, b = [4, 3, 2, 1, 0], [3, 2, 1, 0, 3]
                    a, b = ["A", "B", "I", "D", "C", "A"], ["B", "I", "D", "C", "B", "D"]
                    for i, j in zip(a,b):
                        # group = group[group.layer=="ORI"]
                        # To, from:
                        A = group[group.dock==i]
                        B = group[group.dock==j]
        
                        if A.shape[0]!=0 and B.shape[0]!=0:
                            d = np.sqrt(((np.nanmean(A.x)-np.nanmean(B.x))**2) + (np.nanmean(A.y)-np.nanmean(B.y))**2)
                            names.append(name)
                            distances.append(d)
                            section.append(f"{i}{j}")
                            layername.append(str(l))
                            group_number.append(g)
                                                
                except Exception as e:
                    print(e)

    distance = pd.DataFrame({"sample":names, 
                             "group":group_number, 
                             "distance":distances, 
                             "section":section, 
                             "layer":layername})
    return distance 



def refine_docks(distances, locs):
    """EAS
    Refining by filtering out for suspected 90degree rotation errors."""
    
    filtered_locs = []
    layers = distances.groupby("layer")
    for layer_name, layer in layers:
        # Only using the origami as the reference!
        if layer_name == "ORI":
            samples = layer.groupby("sample")
            for exp_name, sample in samples:
                sample_locs = locs[locs["sample"] == exp_name]
                sections = sample.groupby("section")

                # Init list of groups to be removed
                filter_groups = []

                for section_name, section in sections:
                    gm = GaussianMixture(n_components=2, random_state=203, covariance_type="spherical").fit(section.distance.to_numpy().reshape(-1,1))
                    labels_ = gm.predict(section.distance.to_numpy().reshape(-1,1))

                    section["labels"] = labels_

                    if gm.weights_[0] < gm.weights_[1]:
                        filtered = section[section["labels"] == 0]["group"].to_list()
                        filter_groups.extend(filtered)

                    else:
                        filtered = section[section["labels"] == 1]["group"].to_list()
                        filter_groups.extend(filtered)

                # Remove all the locs, that belong to picks from this experiment, where the pick-number has been flagged    
                filtered_locs.append(sample_locs.loc[sample_locs["group"].isin(filter_groups)==False])
    return pd.concat(filtered_locs).drop_duplicates()




# %% ##########################################################################
###############################################################################
# This is the code-running section
if __name__ =="__main__":
        
    print("Using the functions")
    files = ["C5-Biotin-PTO1.0_PTO.hdf5",
            "C5-Biotin-PTO1.0_ORI.hdf5",
            ##
            "C3-3xbiotin_ORI.hdf5",
            "C3-3xbiotin_PTO.hdf5",
            ##
            "C4-3xbiotin-10T_PTO.hdf5",
            "C4-3xbiotin-10T_ORI.hdf5",
            ##
            "C3-1pot biotin_ORI.hdf5",
            "C3-1pot biotin_PTO.hdf5"
    ]

    # clean up and load the files
    master_df = wrangle(files)

    for name, sample in master_df.groupby('sample'):
        print(sample.shape)
        groups = sample.groupby('group')
        print(f"Sample {name} has {groups.ngroups} picks")

    # %% ##########################################################################
    ###############################################################################

    # Rotational alignment
    aligned_sample = pd.concat(
        [align(sample, ang_res=5, bin_res=40, std_dev=0.04, n=300)
        for name, sample in master_df.groupby('sample')])

    aligned_sample.to_csv(f"Steps/{date}_clusters.csv")
    
    # Filter for 5-point origamis
    aligned_sample = pd.concat(
        [filter_ori(sample, std_dev=0.04, n=300)
        for name, sample in aligned_sample.groupby('sample')])

    # RENAME SAMPLE
    print("Saving aligned data")
    aligned_sample.to_csv(f"Steps/{date}_aligned.csv")

    #%%
    aligned_sample = pd.read_csv(f"Steps/{date}_aligned.csv")
    print("Renaming docks")
    renamed_sample = rename_docks(aligned_sample)
    renamed_sample.to_csv(f"Steps/{date}_renamed.csv")

    renamed_sample = pd.read_csv(f"Steps/{date}_renamed.csv")
    distance_df = distances(renamed_sample)
    distance_df.to_csv(f"Steps/{date}_distances_grouped.csv")
    distance_df = pd.read_csv(f"Steps/{date}_distances_grouped.csv")


    #%% ###########################################################################
    ###############################################################################
    # Refine sample using GMMdecomp

    print("refining")
    refined_sample = refine_docks(distance_df, renamed_sample)
    print("saving")
    refined_sample.to_csv(f"Steps/{date}_refined.csv")

    samples = refined_sample.groupby('sample')
    for name, sample in refined_sample.groupby("sample"):
        print(sample.shape)
        groups = sample.groupby('group')
        print(f"Sample {name} has {groups.ngroups} groups")

    print("recalculating distances")
    distance_df = distances(refined_sample)
    distance_df.to_csv(f"Steps/{date}_distances_refined.csv")

    # %%
    print("Data processing done!")