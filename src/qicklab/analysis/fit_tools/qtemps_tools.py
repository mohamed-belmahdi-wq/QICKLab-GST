"""
qtemps_tools.py

These fitting equations are focused on extracting thermal temperatures from population logs.

Dependencies:
    - numpy, sklearn

Usage:
    Import the module and use the functions such as fit_double_gaussian_midpoint_ssfqtemps, ssf_fit_two_gaussians_midpoint_qtemps as needed.

Theme of this file:
This file contains fitting logic. If you want to draw plots, please go to src/qicklab/analysis/plotting. For experimental run sequences, please go to src/qicklab/hardware/programs.
"""

import numpy as np
from sklearn.mixture import GaussianMixture

def fit_double_gaussian_midpoint_ssfqtemps(iq_data):  # iq_data is either ig_new or ie_new (IQ data post-rotation)
    """
    This function can fit the SSF ground state data to a double gaussian, and calculate the population threshold by
    finding the midpoint between the means of the two gaussians. Can also be used on the First excited state SSF data but
    for qubit temperature calculations the user should only provide ig_new.

    Serves the same purpose as fit_double_gaussian_with_full_coverage(), but sets the population threshold
    as the midpoint between the two Gaussian means instead of the crossing point of the two gaussians. Also calculates
    the populations properly, since fit_double_gaussian_with_full_coverage used labels and was less accurate.

    Returns:
      Pg, Pe, gmm, means, sigmas, weights,
      threshold_mid, threshold_mid_err, ground_gaussian, excited_gaussian,
      ground_data, excited_data, iq_data

      Note: threshold_mid_err is the 1-sigma uncertainty on `threshold_mid`, estimated via GMM responsibilities.
      On the other hand, 'sigmas' contains the sigma value of each gaussian in the double gaussian fit.
    """
    # fit GMM
    gmm = GaussianMixture(n_components=2)
    gmm.fit(iq_data.reshape(-1, 1))

    means = gmm.means_.flatten()
    sigmas = np.sqrt(gmm.covariances_).flatten()
    weights = gmm.weights_

    # identify which component is "ground" (lower mean)
    ground_gaussian = np.argmin(means)
    excited_gaussian = 1 - ground_gaussian

    # compute midpoint threshold
    threshold_mid = 0.5 * (means[ground_gaussian] + means[excited_gaussian])

    # ----------------------------- Estimate each gaussian mean's uncertainty using responsibilities ------------------------
    all_i = iq_data.reshape(-1, 1)
    resp = gmm.predict_proba(all_i)  # shape = (Nshots, 2)
    rg = resp[:, ground_gaussian]  # "ground" responsibility per shot
    re = resp[:, excited_gaussian]  # "excited" responsibility per shot

    N_g = rg.sum()  # effective number of points in ground cluster
    N_e = re.sum()  # effective number of points in excited cluster

    sigma_g = sigmas[ground_gaussian]
    sigma_e = sigmas[excited_gaussian]

    # sigma_{mu_g} ~= sigma_g / sqrt(N_g), sigma_{mu_e} ~= sigma_e / sqrt(N_e)
    sigma_mu_g = sigma_g / np.sqrt(N_g) if N_g > 0 else 0.0
    sigma_mu_e = sigma_e / np.sqrt(N_e) if N_e > 0 else 0.0

    # Propagate into sigma_threshold = 1/2 * sqrt(sigma_{mu_g}^2 + sigma_{mu_e}^2)
    threshold_mid_err = 0.5 * np.sqrt(sigma_mu_g ** 2 + sigma_mu_e ** 2)
    # ------------------------------------------------------------------------

    # Split using threshold
    ground_data = iq_data[iq_data <= threshold_mid]
    excited_data = iq_data[iq_data > threshold_mid]

    # Compute populations
    Pg = len(ground_data) / len(iq_data)
    Pe = len(excited_data) / len(iq_data)

    return Pg, Pe, gmm, means, sigmas, weights, threshold_mid, threshold_mid_err, ground_gaussian, excited_gaussian, ground_data, excited_data, iq_data

def ssf_fit_two_gaussians_midpoint_qtemps(ig_new: np.ndarray, ie_new: np.ndarray):
    """
    Fits a two component GMM (double gaussian) to all shots (ig_new + ie_new) and chooses the
    threshold as the midpoint between the two component means.
    Also returns a 1-sigma error on that midpoint.

    Returns
    -------
    thresh           : (mu_g + mu_e) / 2
    thresh_err       : The 1-sigma uncertainty on that midpoint threshold, estimated by
                       propagating the GMM-responsibility-based errors of each Gaussian mean.
    means, sigmas    : np.ndarray shape (2,)
    weights          : np.ndarray shape (2,)
    ground_idx       : component index for ground cluster
    excited_idx      : component index for excited cluster
    """

    # Fit a 2-component Gaussian mixture
    all_i = np.concatenate([ig_new, ie_new]).reshape(-1, 1)

    gmm = GaussianMixture(n_components=2, covariance_type="full")
    gmm.fit(all_i)

    means = gmm.means_.flatten()
    sigmas = np.sqrt(gmm.covariances_).flatten()
    weights = gmm.weights_

    ground_idx, excited_idx = np.argsort(means)  # smaller mean = ground
    mu_g, mu_e = means[ground_idx], means[excited_idx]
    sigma_g = sigmas[ground_idx]
    sigma_e = sigmas[excited_idx]

    # Mid-point threshold
    threshold = 0.5 * (mu_g + mu_e)

    #-----------Estimate sigma_mean for each Gaussian via responsibilities (the uncertaintiy of each mean)----
    resp = gmm.predict_proba(all_i)  # shape = (Nshots, 2)
    rg = resp[:, ground_idx]  # "ground" responsibility per shot
    re = resp[:, excited_idx]  # "excited" responsibility per shot

    N_g = rg.sum()  # effective number of points in ground cluster
    N_e = re.sum()  # effective number of points in excited cluster

    sigma_mu_g = sigma_g / np.sqrt(N_g) if N_g > 0 else 0.0
    sigma_mu_e = sigma_e / np.sqrt(N_e) if N_e > 0 else 0.0

    # Propagate into sigma_threshold
    thresh_err = 0.5 * np.sqrt(sigma_mu_g ** 2 + sigma_mu_e ** 2)
    # ---------------------------------------------------------------------------------------------------

    return threshold, thresh_err, means, sigmas, weights, ground_idx, excited_idx
