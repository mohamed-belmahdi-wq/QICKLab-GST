"""
AnaFastRelEx.py

This script calculates relaxation and excitation rates from your data. It is a way to get a sanity check on your transition probabilities.

Dependencies:
    - AnalysisClass, analysis_specific_tools, datahandling, datetime, math, numpy, os, time, utils

Usage:
    Import the module and use the functions such as AnaFastRelEx, load_all, run_unbinned_waveform_analysis, get_oneminusdifference_states_numpy, run_complementary_analysis and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np
import math
import time # Do I need this?

## QICKLAB methods
from ..datahandling.datafile_tools import find_h5_files, load_h5_data, get_data_field
from .analysis_tools.shot_tools  import rotate_and_threshold, get_states, get_states_numpy, get_times, post_selection, post_selection_no_dimension_change, post_selection_no_dimension_change_numpy
from .AnalysisClass import AnalysisClass

class AnaFastRelEx(AnalysisClass):

    #Expt_name is the name of the subdirectory within the Data_h5 directory in our
    #standardized data storage format    
    expt_name = "fastrelex_ge"
    datagroup = "FastRelEx"
    folder = "study_data"

    #Input keys needed that are not necessarily extracted from taken data
    #What should we put here?
    required_ana_keys = ["theta", "threshold", "time_binning", "us_per_rep", "rounds"]
    optional_ana_keys = []
    
    def load_all(self, verbose=False):        
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset. Note that n is the number of data rounds
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name,
                                               qubit_index=self.qubit_index if self.folder=="optimization" else None,
                                               folder=self.folder)
        
        dates = []
        I_shots = []
        Q_shots = []

        ## For each file in the dataset, load the data, pull specific data fields and save it to
        ## the output directory
        #for i, h5file in enumerate(h5_files):
        for i in self.ana_params["rounds"]:
            print(f"index i is {i}")
            ## Load the selected H5 data into a dictionary.
            #load_data = load_h5_data(os.path.join(data_path, h5file), self.datagroup, save_r=1)
            load_data = load_h5_data(os.path.join(data_path, h5_files[i]), self.datagroup, save_r=1)

            ## Extract parameters of interest. NSteps should be 1, since there's no "sweep" here.
            ## Reps should be 500k-ish, enough to cover a few seconds of datataking
            reps = int(len(get_data_field(load_data, self.datagroup, self.qubit_index, 'I')))

            ## Get timestamps of each file. May want to see in the future if we can get pre-shot-start timestamp and post-shot-end
            ## timestamp as additional info?
            timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
            dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))

            ## Appending I_shots and Q_shots should just add another "row" to the array and not concatenate.
            ## This allows us to identify time gaps
            I_shots.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'I'))
            Q_shots.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Q'))

        ## Print for debugging
        if verbose:
            print("I(shape):", np.shape(I_shots), "Q(shape):", np.shape(Q_shots))
            print("# reps: ", reps)

        ## Save necessary data to directory
        analysis_data["dates"] = dates
        #analysis_data["n"] = n
        analysis_data["n"] = len(self.ana_params["rounds"])
        print(analysis_data["n"])
        analysis_data["reps"] = reps
        analysis_data["I"] = I_shots
        analysis_data["Q"] = Q_shots

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data


    # Run an analysis looking at the unbinned waveforms. Arguments:
    # .
    # .
    # Output (in the form of analysis_result entries)
    # 1. states numpy array, dimension [nRounds x nShotsPerRound]
    # 2. oneminusdifference_states numpy array, dimension [nRounds x nShotsPerRound]
    # 3. times numpy array, dimension [1 x nShotsPerRound]
    # 4. stacked_states_passing_cuts numpy array, dimension [nRounds x next_n_states_stacked]
    # 5. stacked_oneminusdifference_states_passing_cuts numpy array, dimension [nRounds x next_n_states_stacked]
    # 6. relative_times_waveforms_passing_cuts numpy array, dimension [next_n_states_stacked]
    def run_unbinned_waveform_analysis(self, verbose=False, restriction=100):

        ## Create a container for the output
        analysis_result = {}

        ## For each file in the dataset, use the information saved in self.analysis_data
        ## to do something, and save it to the output dictionary

        
        # Get the post-thresholding (but pre-post-processing) states and the times at which they occurred
        states = get_states_numpy(
            self.analysis_data["I"],
            self.analysis_data["Q"],
            self.analysis_data["n"],
            self.ana_params["theta"],
            self.ana_params["threshold"],
        )
        times = get_times(states[0],self.ana_params["us_per_rep"])

        # Cast the states array to an integer array
        states = states.astype(int)
        
        #Pseudocode:
        # 1. Convert the states numpy array into an array of "difference values" (1-fabs(the change since the last shot))
        # 2. Loop through each waveform and for each sample, run logic that says:
        #    - Demand that the last measured state value is zero
        #    - Demand that the last N measured "state difference" values were 0 (i.e. we've been pinging back and forth)
        #    - Demand that the current measured state value is zero
        #    - Take the next N shots' difference values and add them to a stack for plotting
        #    - Take the next N shots' shot values and add them to a stack for plotting
        #    - Jump forward N shots and restart
        oneminusdifference_states = self.get_oneminusdifference_states_numpy(states)

        
        #Little too complicated to do with a simple mask, I think...
        previous_zeroes_required_in_oneminusdiff = self.ana_params["unbinnedana__previous_zeroes_required_in_oneminusdiff"]
        next_n_state_values = self.ana_params["unbinnedana__next_n_state_values"]
        stacked_states_passing_cuts = np.zeros(shape=(self.analysis_data["n"],next_n_state_values))
        stacked_oneminusdifference_states_passing_cuts = np.zeros(shape=(self.analysis_data["n"],next_n_state_values))
        relative_times_states_passing_cuts = times[0:next_n_state_values]
        stack_denominators = np.zeros(self.analysis_data["n"])
        for aRound in np.arange(self.analysis_data["n"]):
            oneminusdifference_waveform = oneminusdifference_states[aRound]
            waveform = states[aRound]
            
            
            # Loop over waveform samples
            next_n_states_stacked = np.zeros(next_n_state_values)
            next_n_oneminusdifference_states_stacked = np.zeros(next_n_state_values)
            stack_denominator=0
            skipCycles=0
            setsOf5Zeroes=0
            for iShot, shot in enumerate(waveform):

                #If we're near the beginning or end, don't do anything
                if iShot <= 500 or iShot >= len(waveform)-500:
                    continue

                if skipCycles > 0:
                    #print("skipCycles is {0}".format(skipCycles))
                    skipCycles -= 1
                    continue

                #Take the average of the next and last 500 bins
                #rollingavg = np.average(waveform[iShot-500:iShot+500])
                
                #Otherwise, look to see if there is ever a scenario where the next 8 bins all have zeroes.
                if np.sum(waveform[iShot:iShot+5]) == 0:
                    #print("Rolling average is currently: {0}".format(rollingavg))
                    setsOf5Zeroes += 1
                    #print("ALERT! NEXT 5 BINS ARE ALL ZERO! THIS IS STATISTICALLY SIGNIFICANT!")
                    skipCycles = 5
                    
                
                ## If in the last shot we made a measurement, skip the next several so as not to convolve things into mush
                #if skipCycles > 0:
                #    #print("skipCycles is {0}".format(skipCycles))
                #    skipCycles -= 1
                #    continue
                #
                ## If we're at the beginning, don't do anything (need previous_zeroes_required_in_oneminusdiff samples)
                #if iShot <= np.max([next_n_state_values,previous_zeroes_required_in_oneminusdiff]) or iShot >= len(waveform)-np.max([next_n_state_values,previous_zeroes_required_in_oneminusdiff]):
                #    continue
                #
                ## Check if the last previous_zeroes_required_in_oneminusdiff are all zero. If they're not, then continue.
                #if np.sum(oneminusdifference_waveform[iShot-previous_zeroes_required_in_oneminusdiff:iShot]) != 0:
                #    continue
                #
                #
                ## Check if the sum of the next N waveform samples is less than some fraction. If it is not, continue
                ##print ("sum of next next_n_state_values shots: {0}".format(np.sum(waveform[iShot+1:iShot+next_n_state_values])))
                ##print ("also, that array: ")
                ##print (waveform[iShot+1:iShot+next_n_state_values])
                #if np.sum(waveform[iShot+1:iShot+next_n_state_values]) > (float(next_n_state_values) * 0.3):
                #    continue
                #
                ## Check if the last waveform sample is zero. If it is not, then continue.
                #if waveform[iShot-1] != 0:
                #    continue
                #
                ## Check if the current waveform sample is zero. If it is not, then continue.
                #if waveform[iShot] != 0:
                #    continue
                #
                #
                ## If we've passed these cuts, then we add to our stacks and tell the code to skip the next_n_state_values so we don't add
                ## all of these with all next_n_state_value translations
                ##print("Adding to the stack.")
                #skipCycles = next_n_state_values
                #next_n_states = waveform[iShot:iShot+next_n_state_values]
                #next_n_oneminusdifference_states = oneminusdifference_waveform[iShot:iShot+next_n_state_values]
                #next_n_states_stacked = np.add(next_n_states,next_n_states_stacked)
                #next_n_oneminusdifference_states_stacked = np.add(next_n_oneminusdifference_states,next_n_oneminusdifference_states_stacked)
                #stack_denominator += 1
                
            #Stack and divide
            print("stack denominator for round {0}: {1}".format(aRound,stack_denominator))
            print("sets of 5 zeroes for round {0}: {1}".format(aRound,setsOf5Zeroes))
            stacked_states_passing_cuts[aRound] = next_n_states_stacked / stack_denominator
            stacked_oneminusdifference_states_passing_cuts[aRound] = next_n_oneminusdifference_states_stacked / stack_denominator
            stack_denominators[aRound] = stack_denominator

        analysis_result["states"] = states
        analysis_result["oneminusdifference_states"] = oneminusdifference_states
        analysis_result["times"] = times
        analysis_result["stacked_states_passing_cuts"] = stacked_states_passing_cuts
        analysis_result["stacked_oneminusdifference_states_passing_cuts"] = stacked_oneminusdifference_states_passing_cuts
        analysis_result["relative_times_states_passing_cuts"] = relative_times_states_passing_cuts
        analysis_result["stack_denominators"] = stack_denominators

        ### Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result
            

    # This gets the "1 - abs(change since the last state measured)" from our waveforms.
    # This should basically give a flat waveform if we're pinging back and forth between 0 and 1. Arguments:
    # 1. States numpy array, with dimensions [nRounds x nShotsPerRound]
    def get_oneminusdifference_states_numpy(self, states):

        # Create an output array:
        difference_states = np.zeros(shape=states.shape)

        # Create a mask to roll the states array forward by one
        rolled_forward = np.roll(states,1,axis=1)
        abs_inverse_difference = 1-np.absolute(np.subtract(states,rolled_forward))
        return abs_inverse_difference
        

    def run_complementary_analysis(self, verbose=False, restriction=100):

        ## Create a container for the output
        analysis_result = {}

        ## For each file in the dataset, use the information saved in self.analysis_data
        ## to do something, and save it to the output dictionary

        
        # Get the post-thresholding (but pre-post-processing) states and the times at which they occurred
        states = get_states_numpy(
            self.analysis_data["I"],
            self.analysis_data["Q"],
            self.analysis_data["n"],
            self.ana_params["theta"],
            self.ana_params["threshold"],
        )
        times = get_times(states[0],self.ana_params["us_per_rep"])
        print(np.shape(states))
        print(np.shape(times))
        print("Done with getting states (numpy). states:")
        print(states)

        # Do a postselection using shot tools. We'll keep the dimensions of states_post the same as the dimension of states
        states_post = post_selection_no_dimension_change_numpy(
            states,
            self.analysis_data["n"],
            self.ana_params["postprocessing_technique"],
        )
        print("Done with post-selection. states_post:")
        np.set_printoptions(edgeitems=20)
        print(states_post)

        # Do binning of the post-processed states. With numpy, fast enough to do rolling average in a different function
        binned_states, n_good_samples_per_bin = self.bin_states_complementary_numpy(states_post,
                                                                                    self.analysis_data["n"])

        print("Binned states: ")
        np.set_printoptions(edgeitems=20)
        print(binned_states)
        print("n_good_samples_per_bin: ")
        np.set_printoptions(edgeitems=20)
        print(n_good_samples_per_bin)

        print("Times: ")
        np.set_printoptions(edgeitems=20)
        print(times)
        
        # Do a binning of the times to match.        
        binned_times = self.bin_times_complementary_numpy(times)
                                                          
        
        print("Binned_times: ")
        np.set_printoptions(edgeitems=20)
        print(binned_times)
                       
        # Do a rolling average to estimate the rolling average of the mean
        rolling_avg = self.compute_rolling_avg_of_bin_probabilities_complementary_numpy(binned_states,
                                                                                        self.analysis_data["n"])

        print("Rolling average: ")
        np.set_printoptions(edgeitems=20)
        print(rolling_avg)
        
        ## Using the result of the binned states, compute the uncertainty on the given bin using the binned_states and n_good_samples_per_bin values
        #bin_nSigma_deviation = []
        #bin_sigma = []
        #for iR,aRound in enumerate(binned_states):
        #    bin_nSigma_deviation_this_round = []
        #    bin_sigma_this_round = []
        #    for iB,binVal in enumerate(aRound):
        #        print("Running uncertainty calc, round {0}, bin: {1}".format(iR,iB))
        #        sigma = 0.0
        #        expected_p = baseline_rolling_avg[iR][iB]
        #
        #        #Need to handle some edge cases where I've made the expected p absurdly high to indicate a bad bin
        #        if( expected_p <= 0 or expected_p >= 1.0 ):
        #            expected_p = 1.0
        #        
        #        
        #        #Catch an edge case and make sigma 1                
        #        if(n_good_samples_per_bin[iR][iB] == 0):
        #            sigma = 1.0
        #        else:
        #            sigma = math.sqrt(expected_p*(1.0-expected_p)/n_good_samples_per_bin[iR][iB])                    
        #        baseline = baseline_rolling_avg[iR][iB]
        #
        #        #Catching the edge cases. Anything where sigma is zero or undefined gets bumped to sigma=1
        #        if( sigma == 0 ):
        #            sigma = 1.0
        #        
        #        residual = math.fabs((baseline - binVal)/sigma)
        #        bin_nSigma_deviation_this_round.append(residual)
        #        bin_sigma_this_round.append(sigma)
        #    bin_sigma.append(bin_sigma_this_round)
        #    bin_nSigma_deviation.append(bin_nSigma_deviation_this_round)
        #
        #
        
        analysis_result["states"] = states
        analysis_result["times"] = times
        analysis_result["states_post"] = states_post
        analysis_result["binned_states"] = binned_states
        analysis_result["binned_times"] = binned_times
        analysis_result["n_good_samples_per_bin"] = n_good_samples_per_bin
        analysis_result["baseline_rolling_avg"] = rolling_avg
        #analysis_result["bin_deviation_significance_sigmas"] = bin_nSigma_deviation
        #analysis_result["bin_sigma"] = bin_sigma

        ### Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result

    
        
    # This algorithm bins states according to whatever coarse-binning you want. Arguments
    # 1. states_post: postprocessed state info, numpy array of shape [nRounds,nShotsPerRound]
    # 3. Number of rounds
    def bin_states_complementary_numpy(self, states_post, n ):

        n_samples_in_waveform = states_post.shape[1]
        binned_states = np.empty(shape=(n,int(n_samples_in_waveform / self.ana_params["n_samples_per_bin_complementary"])))
        n_good_samples_per_bin = np.empty(shape=(n,int(n_samples_in_waveform / self.ana_params["n_samples_per_bin_complementary"])))
        
        #Loop over rounds
        for aRound in np.arange(n):

            #For each of them, let's take the
            n_samples_per_bin = self.ana_params["n_samples_per_bin_complementary"]
            this_round_states_post = states_post[aRound,:]

            # Because some of our entries are -1, we need to do a couple of things here:
            # 1. Make a mask to note the set of non-negative values (setting to 1) -- summing this over the n_samples_to_bin gives denominator.
            #    We do this by:
            #    a. Adding 0.5 element-wise (to give 1.5, 0.5, and -0.5 as potential values)
            #    b. Dividing element-wise by the absolute value (giving +1 for nonnegatives and -1 for negatives)
            #    c. Adding 1 (to give +2 for nonnegatives and 0 for negatives)
            #    d. Multiplying by 0.5 (to give +1 for nonnegatives and 0 for negatives)
            #    Summing this with the reshape line gives the "number of samples/shots that pass the cut per bin" (i.e. the denominator of a probability)
            
            half_incremented = (this_round_states_post + 0.5)
            mask_nonnegative = 0.5 * (half_incremented / np.absolute(half_incremented) + 1)
            this_round_nonnegative_status_binned = mask_nonnegative.reshape(-1,n_samples_per_bin).sum(axis=1) #Denominator

            # 2. Use the above mask to actually produce the numerator of the probability (i.e. sum over the n_samples_per_bin but weighted by the values of the shots)
            this_round_nonnegative_vals_binned = (mask_nonnegative * this_round_states_post).reshape(-1,n_samples_per_bin).sum(axis=1) #Numerator

            # 3. Divide binwise to get the probability per shot.
            this_round_probability_per_bin = this_round_nonnegative_vals_binned / this_round_nonnegative_status_binned

            binned_states[aRound] = this_round_probability_per_bin
            n_good_samples_per_bin[aRound] = this_round_nonnegative_status_binned
            
            #print("round: {0}".format(aRound))
            #print("this_round_nonnegative_status_binned = ")
            #np.set_printoptions(edgeitems=20)
            #print(this_round_nonnegative_status_binned)

            #print("this_round_nonnegative_vals_binned = ")
            #np.set_printoptions(edgeitems=20)
            #print(this_round_nonnegative_vals_binned)

            #print("this_round_probability_per_bin = ")
            #np.set_printoptions(edgeitems=20)
            #print(this_round_probability_per_bin)

                       

        return binned_states, n_good_samples_per_bin
    
    # This is a bin_states algorithm written in a different way. Arguments
    # 1. states_post: postprocessed state info, list of arrays with dimension (rounds x nReps)
    # 2. times_post: postprocessed time info, list of arrays with dimension (rounds x nReps)
    # 3. Number of rounds
    def bin_states_complementary(self, states_post, times_post, n ):

        binned_states = []
        n_good_samples_per_bin = []
        binned_times = []
        baseline_rolling_avg = []
        baseline_rolling_avg_times = []
        
        # There are two averaging scales. The first is the "bin" scale (nSamplesPerBin), and the second is a longer-timescale
        # rolling average that will help us define a baseline at any given point in time (to which we can compare an individual bin)
        nSamplesPerBin = self.ana_params["n_samples_per_bin_complementary"]
        nBinsForRollingAvg = self.ana_params["n_bins_for_rolling_avg_complementary"]
        
        #Going to do a 2D for loop even though I know it takes a little while
        for aRound in np.arange(n):
            print("In bin_states_complementary, aRound: {0}".format(aRound))
            binned_states_this_round = []
            n_good_samples_per_bin_this_round = []
            binned_times_this_round = []
            baseline_rolling_avg_this_round = []
            baseline_rolling_avg_times_this_round = []
            
            #Looping over time slices in round
            rolling_sum = 0 #This is a sum of individual shots
            n_good_samples_this_bin = 0
            nBinsCompleted = 0
            current_baseline_rolling_avg = 0
            for iT, timeslice in enumerate(states_post[aRound]):

                print("In bin_states_complementary, timeslice: {0}".format(iT))
                #If we're on every nth (defined by the number of samples per bin), then push back rolling sum into binned_states_this_round
                if iT % nSamplesPerBin == 0:

                    #Compute an average of the last 10 bins (non-inclusive of the one we're currently on)
                    rollingAvgThisBin = 0 #This is the rolling average over the last N bins (each composed of many shots)
                    if( float(iT) / float(nSamplesPerBin) > nBinsForRollingAvg ):
                        lengthOfBinnedStates = len(binned_states_this_round)
                        for iBin in np.arange(nBinsForRollingAvg):
                            rollingAvgThisBin += binned_states_this_round[lengthOfBinnedStates-1-iBin]
                            
                    rollingAvgThisBin /= nBinsForRollingAvg
                    baseline_rolling_avg_this_round.append(rollingAvgThisBin)
                    baseline_rolling_avg_times_this_round.append(times_post[aRound][iT])
                    
                    
                    #Handle an edge case of no good samples in this bin, and make the result nonsensical so we can see obviously
                    #that something funky is going on. Also, push this info back into the baseline rolling average
                    if n_good_samples_this_bin == 0:
                        binned_states_this_round.append(2)
                        current_baseline_rolling_avg += 10000
                    else:
                        binned_states_this_round.append(float(rolling_sum)/float(n_good_samples_this_bin))
                        current_baseline_rolling_avg += float(rolling_sum)/float(n_good_samples_this_bin)
                        
                    n_good_samples_per_bin_this_round.append(n_good_samples_this_bin)
                    binned_times_this_round.append(times_post[aRound][iT])

                    # Now that we're done, reset our sum and n_good_samples_this_bin so we can restart for the next bin
                    rolling_sum = 0
                    n_good_samples_this_bin = 0


                #For all samples, add one to the rolling average if it's a good postprocessed value
                #1. If the timeslice is not -1, then it's a good postprocessed value. Add this to the sum
                #2. If the timeslice is not -1, then also add this to the number of good samples in this bin
                if timeslice != -1:
                    rolling_sum += timeslice
                    n_good_samples_this_bin += 1
                    
            #Now that we're done, append the arrays to the output
            binned_states.append(binned_states_this_round)
            n_good_samples_per_bin.append(n_good_samples_per_bin_this_round)
            binned_times.append(binned_times_this_round)
            baseline_rolling_avg.append(baseline_rolling_avg_this_round)
            baseline_rolling_avg_times.append(baseline_rolling_avg_times_this_round)

        print("length of rolling avg data [0]: {0}".format(len(baseline_rolling_avg[0])))
        
            
        return binned_states, n_good_samples_per_bin, binned_times, baseline_rolling_avg, baseline_rolling_avg_times
        

    # This uses a convolution to compute the rolling average of the binned states. Note here that the value associated with a given point
    # is a rolling average of 1/2 of the kernel's points before it and 1/2 the kernel's points after it, not a true rolling average "up to that time." Arguments:
    # 1. The binned_states (here, representing probabilities averaged over a bin). Is a numpy array with shape [nRounds x nBinsPerRound]
    # 2. nRounds
    # Return value: a numpy array with shape [nRounds x nBinsPerRound], with the first and last n_bins_for_rolling_avg/2 of each round set having edge effects
    #               i.e. not having the full rolling average value.
    def compute_rolling_avg_of_bin_probabilities_complementary_numpy( self, binned_states, n ):

        #Establish output objects
        n_bins_in_waveform = binned_states.shape[1]
        binned_states_rolling_avg = np.empty(shape=(n,n_bins_in_waveform))
        n_bins_for_rolling_avg = self.ana_params["n_bins_for_rolling_avg_complementary"]
    
        #Loop over the rounds
        for aRound in np.arange(n):

            #Convolve this round with a kernel of ones (unweighted convolution) and then divide by the n_bins_for_rolling avg
            binned_states_this_round = binned_states[aRound]
            convolved_binned_states_this_round = np.convolve(binned_states_this_round, np.ones(n_bins_for_rolling_avg),'same') / n_bins_for_rolling_avg
            binned_states_rolling_avg[aRound] = convolved_binned_states_this_round
    
        return binned_states_rolling_avg


    
    # This takes the times of all individual shots and bins them according to the same binning scheme used in the bin_states functions. Here we take
    # the minimum of all of the times associated with a bin and make it the one for the bin. Arguments:
    # 1. times: a numpy array with shape [nShotsPerRound]
    # Return value: a numpy array with shape [nShotsPerRound / n_samples_per_bin]
    def bin_times_complementary_numpy(self, times):    
        binned_times = times.reshape(-1,self.ana_params["n_samples_per_bin_complementary"]).min(axis=1)
        return binned_times
            
        
        
    
    
#------------------------- Original analysis ------------------------

    def run_analysis(self, verbose=False):

        ## Create a container for the output
        analysis_result = {}

        ## For each file in the dataset, use the information saved in self.analysis_data
        ## to do something, and save it to the output dictionary

        states = get_states(
            self.analysis_data["I"],
            self.analysis_data["Q"],
            self.analysis_data["n"],
            self.ana_params["theta"],
            self.ana_params["threshold"],
        )

        print(np.shape(states))
        print(states[0])

        states_post, times_post = post_selection(
            states,
            self.ana_params["us_per_rep"],
            self.analysis_data["n"],
        )

        bin_edges, binned_states = self.bin_states(states_post, times_post, self.analysis_data["n"])

        analysis_result["states_post"] = states_post
        analysis_result["times_post"] = times_post
        analysis_result["bin_edges"] = bin_edges
        analysis_result["binned_states"] = binned_states

        ## Save the output dictionary to the class instance and then return it
        self.analysis_result = analysis_result
        return analysis_result


    def bin_states(self, states_post, times_post, n):
        # n: number of datataking rounds
        # states_post: list of size n, where each entry is a list of the post-processed states
        # times_post: list of size n, where each entry is a list of the start time corresponding to each post-processed state
        # bin_edges: returns array of start times of each time increment/bin
        # binned_states: returns array of average of post-processed states in each time increment

        ## define bin edges of a fixed time increment using the analysis parameter time_binning
        ## currently user input is number of bins, could change to length of bin in future
        bin_edges = np.linspace(0, self.ana_params["us_per_rep"] * 0.000001 * self.analysis_data["reps"], num=self.ana_params["time_binning"])
        binned_states = []


        for round in np.arange(n):
            ## bin the data one round at a time
            this_states = states_post[round]
            this_times = times_post[round]

            ## digitize returns an array of integers which are the indices of the time increment (bin) each time falls into
            bins = np.digitize(this_times, bin_edges)
            this_avg = []
            # for each time increment (bin), average the post-selected states in that bin
            for i in np.arange(0, len(bin_edges)):
                ## get indices of times/states which fall into the selected time increment (bin)
                idx = [j for j, x in enumerate(bins) if x == i]

                ## get values of the post-selected states which fall into the selected time increment (bin)
                vals_in_bin = [this_states[k] for k in idx]

                ## build a list of average post-selected state in each time increment (bin)
                this_avg.append(np.mean(vals_in_bin))

            binned_states.append(this_avg)

        return bin_edges, binned_states




    
