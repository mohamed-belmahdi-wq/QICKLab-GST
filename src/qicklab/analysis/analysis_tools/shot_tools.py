import numpy as np
import matplotlib.pyplot as plt

from ..plotting.t1_plotting import plot_normalized_residuals

def process_shots(I_shots, Q_shots, n, steps, theta, threshold, thresholding=True, axis=0, return_per_point_errs = False):
    """
        Process shots to get:
          - p_excited[round][step]: either excited-state probability (thresholding=True)
                                    or mean rotated I value (thresholding=False)
          - p_errs[round][step]: per-point 1-sigma error bars

        When thresholding=True:
            p_excited comes from the Wilson-center probability
            p_errs comes from the Wilson half-width (1-sigma).
        When thresholding=False:
            p_excited is the mean of i_new
            p_errs is the standard error of the mean.
    """
    # Arianna asks: so this does not subtract offset and normalize to readout window?
    p_excited = []
    p_errs = []  # NEW: per-point errors

    for round in np.arange(n):
        p_excited_in_round = []
        p_errs_in_round = []

        for idx in np.arange(steps):
            if  axis==0:
                this_I = I_shots[round][:, idx]
                this_Q = Q_shots[round][:, idx]
            elif axis==1:
                this_I = I_shots[round][idx,:]
                this_Q = Q_shots[round][idx,:]

            i_new, q_new, states = rotate_and_threshold(this_I, this_Q, theta, threshold)

            if not thresholding:
                states = np.mean(i_new) # average of shots

                # Get per-point errors of the T1 curve
                i_arr = np.asarray(i_new)
                N = i_arr.size # # number of shots per delay time
                if N > 1:
                    sigma = np.std(i_arr, ddof=1) / np.sqrt(N)  # standard error of the mean

                elif N == 1:
                    sigma = 0.0
                else:
                    sigma = np.nan

            else: # thresholding is true (default case)
                states_arr = np.asarray(states, float) # Converted to floats [0., 1., 1., etc]
                N = states_arr.size # count number of shots

                # method: Wilson score interval
                if N > 0:
                    k = states_arr.sum() # sum of excited shots
                    p_hat = k / N # excited state fraction

                    z = 1.0  # Confidence level; 1-sigma equivalent
                    denom = 1 + z * z / N # This “shrinks” the estimate toward 0.5 when N is small.

                    center = (p_hat + z * z / (2 * N)) / denom
                    half_width = z * np.sqrt(
                        (p_hat * (1 - p_hat) / N) + (z * z / (4 * N * N))) / denom

                    p = center  # corrected estimate of probability
                    sigma = half_width # its 1-sigma uncertainty
                else:
                    p = np.nan
                    sigma = np.nan

            p_excited_in_round.append(np.mean(states))
            p_errs_in_round.append(sigma)

        p_excited.append(p_excited_in_round)
        p_errs.append(p_errs_in_round)

    # return errors only if requested
    if return_per_point_errs:
        return p_excited, p_errs
    else:
        return p_excited

## >TODO< This function probably needs to live elsewhere because this is specifically
## for SSF measurements? No. It's used quite broadly in analysis methods
def rotate_and_threshold(Ivals, Qvals, theta, threshold):
    """
    Rotate I/Q samples by angle `theta` (radians) and flag points above a threshold.
    Here, the data has been projected onto i_new.

    Parameters
    ----------
    Ivals : array-like
        In-phase component(s) of the signal.
    Qvals : array-like
        Quadrature component(s) of the signal. Must be broadcast-compatible with `Ivals`.
    theta : float
        Rotation angle in radians. Positive values rotate counterclockwise.
    threshold : float or array-like
        Amplitude threshold applied to the rotated I-component (`i_new`).
        Can be a scalar or broadcast-compatible array.

    Returns
    -------
    i_new : ndarray
        Rotated in-phase component: I*cos(theta) - Q*sin(theta).
    q_new : ndarray
        Rotated quadrature component: I*sin(theta) + Q*cos(theta).
    states : ndarray of bool
        Boolean mask where `i_new > threshold`.
    """
    i_new = Ivals * np.cos(theta) - Qvals * np.sin(theta)
    q_new = Ivals * np.sin(theta) + Qvals * np.cos(theta)

    states = np.array(i_new > threshold)
    states.astype(int) #convert boolean to 1s and 0s
    return i_new, q_new, states

# Getting the states and using numpy arrays to make use of the fast/convenient math
def get_states_numpy(I_shots, Q_shots, n, theta, threshold):
    ## I_shots and Q_shots are arrays of size n x reps, where n is the number of rounds of datataking
    ## this function applies rotation and thresholding to I,Q in each round
    ## the output is an array of size n x reps of states 0 or 1

    # Get the length of the shot array and check that it's self-consistent
    nShots = len(I_shots)
    if( nShots != len(Q_shots) ):
        print("----- WARNING: In get_states_numpy(), I_shots and Q_shots have different lengths! -----")

    # Make the output numpy array
    states = np.empty(shape=(nShots,n))
    print("In get_states_numpy(), state array is: ")
    print(states)

    states = []
    for aRound in np.arange(n):
        # get reps in a given round
        this_I = I_shots[aRound]
        this_Q = Q_shots[aRound]

        # rotate and threshold
        i_new, q_new, states_in_round = rotate_and_threshold(this_I, this_Q, theta, threshold)

        # build output array of states
        states.append(states_in_round)

    #Convert these to numpy array
    states_numpy = np.array(states)

    # this is a temporary sanity check on how the thresholding looks. can change in the future
    # samples the first 500 raw shots and shows the state assignment
    fig, ax = plt.subplots()
    ax.scatter(i_new[0:500], q_new[0:500], c=states_in_round[0:500])
    plt.show()

    return states_numpy

        

def get_states(I_shots, Q_shots, n, theta, threshold):
    ## I_shots and Q_shots are arrays of size n x reps, where n is the number of rounds of datataking
    ## this function applies rotation and thresholding to I,Q in each round
    ## the output is an array of size n x reps of states 0 or 1

    states = []
    for round in np.arange(n):
        # get reps in a given round
        this_I = I_shots[round]
        this_Q = Q_shots[round]

        # rotate and threshold
        i_new, q_new, states_in_round = rotate_and_threshold(this_I, this_Q, theta, threshold)

        # build output array of states
        states.append(states_in_round)


    # this is a temporary sanity check on how the thresholding looks. can change in the future
    # samples the first 500 raw shots and shows the state assignment
    fig, ax = plt.subplots()
    ax.scatter(i_new[0:500], q_new[0:500], c=states_in_round[0:500])
    plt.show()

    return states

# For shots that are all taken one after another, get the times of those shots relative to the first shot. Right now this is done
# very simply with an assumed "us_per_rep" parameter but this can be updated. Arguments:
# 1. states should be a single 1-D array representing a sequence of reps
# 2. us_per_rep is input value based on known pulse sequence (NEEDS TO BE REFINED)
# Sara showed me (Joyce) we can get the us_per_rep by printing out the qick program
def get_times(states, us_per_rep):
    times = np.arange(0, len(states)) * us_per_rep * 0.000001
    return times


def post_selection(states, us_per_rep, n):
    # input is an array of shape n x reps of states (0s and 1s), where n is the number of rounds of datataking
    # post-selection filters the reps with criteria that the previous measurement was in the ground (0) state
    # states_post: returns a list of size n, where each entry is a list of the post-selected states of that round
    # times_post: returns a list of size n, where each entry is a list of the start time of each post-selected rep of that round
    states_post = []
    times_post = []

    # generate array of times corresponding to each rep, unit is [seconds]
    this_times = np.arange(0, len(states[0])) * us_per_rep * 0.000001

    for round in np.arange(0, n):
        this_states = states[round] #apply post-selection one round at a time
        this_states_post = []
        this_times_post = []

        # this loop starts at 1 because we don't have a previous rep for the 0th index
        for rep in np.arange(1, len(this_states)):

            #check if the previous rep is in the ground (0) state
            if this_states[rep-1] == 0:
                #if true, the rep is "valid". add this rep and its time to the output array
                this_states_post.append(this_states[rep])
                this_times_post.append(this_times[rep])

        #build the output lists one round at a time
        states_post.append(this_states_post)
        times_post.append(this_times_post)

    return states_post, times_post


#This is a post-selection that does not change the dimension of the state vector, so that
#we can do an entry-by-entry comparison. Here, the states vector is a 2D numpy array instead
#of a list of lists. Times are not included since we're not changing the array dimension.
#Arguments:
# 1. Set of state values vs. round. This should be a numpy array with shape [nRounds, nShotsPerRound]
# 2. nRounds
# 3. What kind of postselection we want. Options are:
#    - "cut_if_prior_state_excited" -- this is the normal MIT-esque cut
#    - "cut_if_prior_state_ground" -- this is the opposite of the normal MIT-esque cut
#    - "no_cut" -- keep everything.
#Returned:
# 1. Post-selected states. This should be a numpy array with shape [nRounds, nShotsPerRound] where
#    entries that are -1 are the "cut" ones and all others are left.
def post_selection_no_dimension_change_numpy(states, n, post_selection_type):

    #Output containers
    states_post = np.empty(shape=states.shape)
    states_copy = states
    
    #Roll the numpy array one value forward, so that i --> i+1
    mask1 = np.roll(states_copy,1,axis=1)
    
    #Execute logic on the states array in a bulk way according to the postselection type:
    if( post_selection_type == "cut_if_prior_state_excited" ):

        #If the prior (rolled) state is 1, then we set the current state to -1 to indicate nonuse.
        #Make a mask by doing: (1-rolled state) to get zeroes where there is a prior 1
        #Then we keep all elements where there wasn't a prior one by multiplying by mask2
        #Then we make -1 all zeroed out elements where there was a prior one by subtracting mask1
        mask2 = 1-mask1
        states_post = states*mask2 - mask1
        return states_post
        
    elif( post_selection_type == "cut_if_prior_state_ground" ):

        #If the prior (rolled) state is 0, then we set the current state to -1 to indicate nonuse.
        #Make a mask by doing: (rolled state) to get zeroes where there is a prior 0
        #Then we keep all elements where there wasn't a prior zero by multiplying by mask1
        #Then we make -1 all zeroed out elements where there was a prior zero by subtracting (1-mask1)
        mask2 = 1-mask1
        states_post = states*mask1 - mask2
        return states_post
        
    elif( post_selection_type == "no_cut" ):

        #Return literally everything
        return states
        
    else:
        print("----- ERROR: In post_selection_no_dimension_change_numpy(): Unrecognizeable post_selection type: {0} -----".format(post_selection_type))
        
    

#This is a post-selection that does not change the dimension of the state vector, so that
#we can do an entry-by-entry comparison
def post_selection_no_dimension_change(states, us_per_rep, n):
    states_post = []
    times_post = []

    this_times = np.arange(0, len(states[0])) * us_per_rep * 0.000001
    print(np.shape(this_times))

    for round in np.arange(0, n):
        this_states = states[round]
        this_states_post = []
        this_times_post = []
        for rep in np.arange(1, len(this_states)):
            if this_states[rep-1] == 0:
                this_states_post.append(this_states[rep])
                this_times_post.append(this_times[rep])
            else:
                this_states_post.append(-1)
                this_times_post.append(this_times[rep])
            

        states_post.append(this_states_post)
        times_post.append(this_times_post)

    return states_post, times_post


def check_per_point_errs(p_excited, p_errs, fit_curve_data, plot = False, verbose=True):
    """
    Check whether the per-point errors (p_errs) from process_shots()
    behave like proper 1-sigma uncertainties.

    Parameters
    ----------
    p_excited : array-like
        Measured values per point (e.g. Wilson-center probabilities),
        shape can be (n_rounds, n_steps) or flat.
    p_errs : array-like
        Per-point 1-sigma uncertainties (same shape as p_excited).
    fit_curve_data : array-like
        Best-fit model evaluated at the same points as p_excited.
    verbose : bool
        If True, prints mean and std of normalized residuals and a
        qualitative interpretation.

    Returns
    -------
    r : np.ndarray
        1D array of normalized residuals (data - model) / sigma.
    mean_r : float
        Mean of normalized residuals.
    std_r : float
        Standard deviation of normalized residuals.
    """

    p_excited_arr = np.asarray(p_excited, float)
    p_errs_arr = np.asarray(p_errs, float)
    fit_arr = np.asarray(fit_curve_data, float)

    # Flatten everything to 1D arrays
    p_flat = p_excited_arr.ravel()
    s_flat = p_errs_arr.ravel()
    f_flat = fit_arr.ravel()

    if not (p_flat.size == s_flat.size == f_flat.size):
        raise ValueError(
            f"Size mismatch: p_excited({p_flat.size}), "
            f"p_errs({s_flat.size}), fit_curve_data({f_flat.size})"
        )

    # Mask out non-finite or non-positive sigmas
    mask = np.isfinite(p_flat) & np.isfinite(f_flat) & np.isfinite(s_flat) & (s_flat > 0)
    if not np.any(mask):
        raise ValueError("No valid points with finite, positive errors to check.")

    r = (p_flat[mask] - f_flat[mask]) / s_flat[mask]

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))  # sample std

    if verbose:
        print(f"Normalized residuals: mean = {mean_r:.3f}, std = {std_r:.3f}")
        if std_r < 0.9:
            print("→ Width < 1: per-point error bars are likely OVERestimated.")
        elif std_r > 1.1:
            print("→ Width > 1: per-point error bars are likely UNDERESTIMATED.")
        else:
            print("→ Width ~ 1: per-point error bars are roughly consistent with 1-sigma.")

    if plot:
        title = "Distribution of normalized residuals"
        plot_normalized_residuals(r, bins=40, title=title)

    return r, mean_r, std_r
