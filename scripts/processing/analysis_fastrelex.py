import numpy as np
import matplotlib.pyplot as plt
import os

from qicklab.analysis import AnaSSF, AnaAutoThreshold, AnaFastRelEx
from qicklab.utils import get_abs_min

np.random.seed(1001)
############### set values here ###################
study_dir = "/exp/cosmiq/data/QUIET/QICK_data/run6b/6transmon/FastRelEx"
substudy = 'source_on_fast_relaxation_longexposure_substudy1'
data_dir = os.path.join(study_dir, substudy)
dataset = '2025-06-06_14-24-30'

QubitIndex = 4 #zero indexed
analysis_flags = {"get_threshold": True,"check_algo":True, "load_all_data": True, "plot": True,"cross_check_plotting":False,"plot_unbinned_waveform_analysis":False}
selected_round = [73]
threshold = 0 #overwritten when get_threshold flag is set to True
theta = 0 #overwritten when get_threshold flag is set to True
sz=10 #fontsize for plots
#us_per_rep = 17 #Joyce gets from QICK program printout
us_per_rep = 11 #Approximate for 6/1 work (only for Q1) -- went from relax delay of 10 to relax delay of 3
maxSamplesForCrossCheck = 500

res_stark_constant = [-17, 0, 0, 0, -25, 0] # from res stark 2D map
duffing_constant = [220, 1, 1, 1, 100, 1] # from stark 2D map at fixed detunings
anharmonicity = [-173.65, -177.3, -173.74, -171.45, -155.9, -165.9] #from run6 hamiltonian spreadsheet
detuning = [20, 10, 10, 10, 10, 10]
#res_phase = [1.281174, 0, 0, 0, 2.61, 0]
res_phase = [1.281174, -0.1745, 1.48353, 0, 2.61799, 1.5708]
ro_length = [4,14,6,10,5,7]


verbose = True

# --------------------------------------------------------------------------------------------------------
if analysis_flags["get_threshold"]:
    print("Determining threshold...")
    ssf_ana_params = {
            "method": "gauss2",
        }

    
    opt_ssf_ge = AnaSSF(data_dir, dataset, QubitIndex, folder="optimization", ana_params=ssf_ana_params)
    ssf_data = opt_ssf_ge.load_all(verbose=verbose)
    ssf_result = opt_ssf_ge.run_analysis(verbose=verbose) 
    threshold = ssf_result["thresholds"][0] * ro_length[QubitIndex] * 38
    theta = 2 * ssf_result["thetas"][0] - res_phase[QubitIndex]
    #theta = 1.9

# --------------------------------------------------------------------------------------------------------    
if analysis_flags["load_all_data"]:
    print("Loading all data...")

    ana_params = {
        "threshold" : threshold,
        "theta" : theta,
        "time_binning": 25000,
        "n_samples_per_bin_complementary":100,
        "n_bins_for_rolling_avg_complementary":40,
        "us_per_rep": 11, #20 for Q2, 10 for Q1 for 6/1 work
        "rounds": [1,2],#,17,18,19,20,21,22,23,24,25,26],
        "postprocessing_technique": "cut_if_prior_state_excited", #"no_cut"
        "unbinnedana__previous_zeroes_required_in_oneminusdiff":6,
        "unbinnedana__next_n_state_values":6,
        
    }
    
    fastrelex = AnaFastRelEx(data_dir, dataset, QubitIndex, ana_params=ana_params)

    data = fastrelex.load_all(verbose=verbose)
    print("Done loading all data.")    
    result = fastrelex.run_complementary_analysis(verbose=verbose)
    print("Done running analysis.")

    
# --------------------------------------------------------------------------------------------------------
#Plotting for doing cross checks to make sure our analysis is doing what we think it's doing    
if analysis_flags["cross_check_plotting"]:

    #----------------------------------------------------------------------
    #For each round probed, make a scatterplot of the first N raw shots to make sure I/Q blobs aren't drifting
    fraw, axsraw = plt.subplots(1,data["n"], sharey=True, figsize=(12, 4))
    fraw.subplots_adjust(wspace=0.0)
    fraw.suptitle(f'{substudy} dataset:{dataset}, Raw I/Q locations for first several shots')
    if data["n"] == 1:
        axsraw.set_ylabel("Q")
        axsraw.set_xlabel("I")
    else:
        axsraw[0].set_ylabel("Q")
        axsraw[0].set_xlabel("I")

    for i in np.arange(data["n"]):
        
        ## Draw the plot on this_axis_raw
        if data["n"] == 1:
            this_ax_raw = axsraw
        else:
            this_ax_raw = axsraw[i]

        #Get I and Q
        shot_I = data["I"][i]
        shot_Q = data["Q"][i]        
        this_ax_raw.scatter(shot_I[i:maxSamplesForCrossCheck], shot_Q[i:maxSamplesForCrossCheck])
        
    plt.show()
    


    #----------------------------------------------------------------------    
    #Make plots of time series, to check the success of postprocessing
    f, axs = plt.subplots(1,data["n"], sharey=True, figsize=(12, 4))
    f.subplots_adjust(wspace=0.0)
    f.suptitle(f'{substudy} dataset:{dataset}, Comparison of Raw and PostProcessed Shots')
    if data["n"] == 1:
        axs.set_ylabel("Shot Result")
    else:
        axs[0].set_ylabel("Shot Result")
    
    for i in np.arange(data["n"]):
        
        ## Draw the plot on this axis
        if data["n"] == 1:
            this_ax = axs
        else:
            this_ax = axs[i]

        #Select the data. Here, let's plot the state data first
        this_data = result["states"][i][:maxSamplesForCrossCheck]
        this_data_post = result["states_post"][i][:maxSamplesForCrossCheck]
        this_time = result["times"][:maxSamplesForCrossCheck]
        this_time_post = result["times_post"][i][:maxSamplesForCrossCheck]
        this_ax.plot(this_time, this_data,c='b')
        this_ax.plot(this_time_post, this_data_post,c='r')         
        
        
        ## Adjust the plot axis labels
        this_ax.set_xlabel("time [s]")
        this_ax.set_xlim((0, np.max(this_time)))

    plt.show()

# --------------------------------------------------------------------------------------------------------
# Make plots looking at the unbinned waveform analysis where we need better time resolution than
# the binned ones.
if analysis_flags["plot_unbinned_waveform_analysis"]:

    # Sanity check plot: first 100 values of the waveform and the difference waveform, plotted on top of each other    
    f, axs = plt.subplots(2,data["n"], sharey='row',sharex='col', figsize=(12, 4))
    f.subplots_adjust(wspace=0.0)
    f.suptitle(f'{substudy} dataset:{dataset}')
    axs[0][0].set_ylabel("Shot Value")

    # Loop over rounds
    for i in np.arange(data["n"]):
        
        ## Draw the shot plot on this axis
        nShotsToDraw=200
        this_ax=axs[0][i]
        this_data_states = result["states"][i][0:nShotsToDraw]
        this_time = result["times"][0:nShotsToDraw]
        this_ax.plot(this_time, this_data_states, c='b')

        ## Draw the oneminusdiff shot plot on this next axis
        this_ax2=axs[1][i]
        this_data_oneminusdifference_states = result["oneminusdifference_states"][i][0:nShotsToDraw]
        this_ax2.plot(this_time,this_data_oneminusdifference_states,c='r')
                
        ## Adjust the plot axis labels
        this_ax.set_xlabel("time [s]")
        this_ax.set_xlim((0, np.max(this_time)))
        this_ax.set_ylim((0,1))
        if( i != 0 ):
            axs[0][i].set_ylabel(" ")

    plt.show()


    # Second plots: stacked waveforms and stacked difference waveforms
    f, axs = plt.subplots(2,data["n"], sharey='row',sharex='col', figsize=(12, 4))
    f.subplots_adjust(wspace=0.0)
    f.suptitle(f'{substudy} dataset:{dataset}')
    axs[0][0].set_ylabel("Stacked Shot Value")
    axs[1][0].set_ylabel("Stacked (1-abs(difference from last shot)) Value")
    
    # Loop over rounds again and make stacked-waveform plots
    for i in np.arange(data["n"]):

        #Draw the stacked states
        this_ax = axs[0][i]
        this_data_stacked_states_passing_cuts = result["stacked_states_passing_cuts"][i]
        this_time = result["relative_times_states_passing_cuts"]
        this_ax.plot(this_time,this_data_stacked_states_passing_cuts)
        
        #Draw the stacked "1-diff" values
        this_ax2 = axs[1][i]
        this_data_stacked_oneminusdifference_states_passing_cuts = result["stacked_oneminusdifference_states_passing_cuts"][i]
        this_ax2.plot(this_time,this_data_stacked_oneminusdifference_states_passing_cuts)

        print("For round {0}, number of stacks: {1}".format(i,result["stack_denominators"][i]))
        
        ## Adjust the plot axis labels
        this_ax.set_xlabel("time [s]")
        this_ax.set_xlim((0, np.max(this_time)))
        this_ax.set_ylim((0,1))
        if( i != 0 ):
            axs[0][i].set_ylabel(" ")


            
    plt.show()

            
# --------------------------------------------------------------------------------------------------------
if analysis_flags["plot"]:


    print("Beginning plotting.")
    
    f, axs = plt.subplots(3,data["n"], sharey='row',sharex='col', figsize=(12, 4))
    f.subplots_adjust(wspace=0.0)
    f.suptitle(f'{substudy} dataset:{dataset} bins_to_avg={ana_params["n_samples_per_bin_complementary"]}')
    axs[0][0].set_ylabel("P(e)")

    #Draw the p(e) plots
    for i in np.arange(data["n"]):
        ## Draw the plot on this axis
        if data["n"] == 1:
            this_ax = axs[0][0]
        else:
            this_ax = axs[0][i]
        this_data = result["binned_states"][i]
        this_time = result["binned_times"]
        rolling_avg_data = result["baseline_rolling_avg"][i]
        #bin_sigma_data = result["bin_sigma"][i]
        #bin_deviation_significance_sigmas_data = result["bin_deviation_significance_sigmas"][i]

        this_ax.plot(this_time, this_data)
        this_ax.plot(this_time, rolling_avg_data, c='r')
        #this_ax.plot(rolling_avg_times, bin_sigma_data, c='k')         
        
        ## Adjust the plot axis labels
        #axs[i].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
        #axs[i].tick_params('x', labelrotation=45)
        #axs[i].xaxis.set_major_locator(plt.MaxNLocator(2))        
        this_ax.set_xlabel("time [s]")
        this_ax.set_xlim((0, np.max(this_time)))
        this_ax.set_ylim((0,1))
        if( i != 0 ):
            axs[0][i].set_ylabel(" ")


            
        
    #Draw the N-good-samples-per-bin plots
    axs[1][0].set_ylabel("N_good_samples_per_bin")
    for i in np.arange(data["n"]):
        ## Draw the plot on this axis
        if data["n"] == 1:
            this_ax2 = axs[1][0]
        else:
            this_ax2 = axs[1][i]
        this_data2 = result["n_good_samples_per_bin"][i]
        this_time2 = result["binned_times"]
        this_ax2.plot(this_time2, this_data2)         
        
        ## Adjust the plot axis labels
        this_ax2.set_xlabel("time [s]")
        this_ax2.set_xlim((0, np.max(this_time2)))
        this_ax2.set_ylim((0,ana_params["n_samples_per_bin_complementary"]))
        if( i != 0 ):
            axs[1][i].set_ylabel(" ")

    #
    #Draw the significance plots
    #xs[2][0].set_ylabel("Bin Value - Rolling Avg / Expected Sigma")
    #or i in np.arange(data["n"]):
    #   ## Draw the plot on this axis
    #   if data["n"] == 1:
    #       this_ax3 = axs[2][0]
    #   else:
    #       this_ax3 = axs[2][i]
    #   this_data3 = result["bin_deviation_significance_sigmas"][i]
    #   this_time3 = result["binned_times"][i]
    #
    #   this_ax3.plot(this_time3, this_data3)
    #   
    #   ## Adjust the plot axis labels
    #   this_ax3.set_xlabel("time [s]")
    #   this_ax3.set_xlim((0, np.max(this_time)))
    #   this_ax3.set_ylim((0,15))
    #   if( i != 0 ):
    #       axs[2][i].set_ylabel(" ")
    

            
    plt.show()


    # Plot histograms of the probabilities
    for i in np.arange(data["n"]):
        this_data = result["binned_states"][i]
        plt.title("Probability of being in the excited state")
        plt.xlabel("P(e)")
        plt.ylabel("Binned-Samples")
        plt.hist(this_data,bins=int(ana_params["n_samples_per_bin_complementary"]/2.0),range=(0,1.0))
        plt.show()
    


    
    
    ## --------------------------------------------------------
    ## Plot the number of good samples per bin
    #f2, axs2 = plt.subplots(1,data["n"], sharey=True, figsize=(12, 4))
    #f2.subplots_adjust(wspace=0.0)
    #f.suptitle(f'{substudy} dataset:{dataset} bins_to_avg={ana_params["n_samples_per_bin_complementary"]}')
    #if data["n"] == 1:
    #    axs2.set_ylabel("N_good_samples_per_bin")
    #else:
    #    axs2[0].set_ylabel("N_good_samples_per_bin")
    #
    #for i in np.arange(data["n"]):
    #    ## Draw the plot on this axis
    #    if data["n"] == 1:
    #        this_ax = axs2
    #    else:
    #        this_ax = axs2[i]
    #    this_data = result["n_good_samples_per_bin"][i]
    #    this_time = result["binned_times"][i]
    #    this_ax.plot(this_time, this_data)         
    #    
    #    ## Adjust the plot axis labels
    #    #axs[i].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    #    #axs[i].tick_params('x', labelrotation=45)
    #    #axs[i].xaxis.set_major_locator(plt.MaxNLocator(2))
    #    this_ax.set_xlabel("time [s]")
    #    this_ax.set_xlim((0, np.max(this_time)))

    #plt.show()

    
    
    
    #print("Beginning plotting.")
    #
    #f, axs = plt.subplots(1,data["n"], sharey=True, figsize=(12, 4))
    #f.subplots_adjust(wspace=0.0)
    #f.suptitle(f'{substudy} dataset:{dataset} nbins={ana_params["time_binning"]}')
    #if data["n"] == 1:
    #    axs.set_ylabel("P(e)")
    #else:
    #    axs[0].set_ylabel("P(e)")
    #
    #for i in np.arange(data["n"]):
    #    ## Draw the plot on this axis
    #    if data["n"] == 1:
    #        this_ax = axs
    #    else:
    #        this_ax = axs[i]
    #    this_data = result["binned_states"][i]
    #    this_time = result["bin_edges"]
    #    this_ax.plot(this_time, this_data)         
    #    
    #    ## Adjust the plot axis labels
    #    #axs[i].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    #    #axs[i].tick_params('x', labelrotation=45)
    #    #axs[i].xaxis.set_major_locator(plt.MaxNLocator(2))
    #    this_ax.set_xlabel("time [s]")
    #    this_ax.set_xlim((0, np.max(this_time)))
    #
    #plt.show()
