"""
ssf_tools.py

These are the methods used to draw the boundaries for single-shot readouts. They divide the IQ plane to evaluate readout success.

Dependencies:
    - math, numpy

Usage:
    Import the module and use the functions such as compute_ssf_metrics as needed.

Theme of this file:
This file contains fitting logic. If you want to draw plots, please go to src/qicklab/analysis/plotting. For experimental run sequences, please go to src/qicklab/hardware/programs.
"""

import numpy as np
import math
def compute_ssf_metrics(ig, qg, ie, qe, cfg):
    """
    Compute single-shot fidelity (SSF) metrics from IQ data without plotting.

    This function calculates the rotation angle required to align the IQ data, rotates
    the ground (g) and excited (e) state data accordingly, and then computes the fidelity
    based on the overlap of the cumulative histograms of the rotated I data.

    Parameters
    ----------
    ig : array-like
        I data for the ground state.
    qg : array-like
        Q data for the ground state.
    ie : array-like
        I data for the excited state.
    qe : array-like
        Q data for the excited state.
    cfg : dict
        Configuration dictionary containing at least the key "steps" to determine the number
        of histogram bins (e.g., steps in the measurement).

    Returns
    -------
    tuple
        (fid, threshold, theta) where:
          fid : float
              Computed fidelity from the histogram contrast.
          threshold : float
              I value corresponding to the maximum histogram contrast.
          theta : float
              Rotation angle (in radians) used to align the IQ data.
    """
    # Determine the number of histogram bins.

    ig= np.asarray(ig)
    qg = np.asarray(qg)
    ie = np.asarray(ie)
    qe = np.asarray(qe)
    numbins = round(math.sqrt(float(cfg['Readout_Optimization']["steps"])))

    # Compute medians for the unrotated data.
    xg, yg = np.median(ig), np.median(qg)
    xe, ye = np.median(ie), np.median(qe)

    # Compute the rotation angle to align the IQ blobs.
    theta = -np.arctan2((ye - yg), (xe - xg))

    # Rotate the IQ data.
    ig_new = ig * np.cos(theta) - qg * np.sin(theta)
    ie_new = ie * np.cos(theta) - qe * np.sin(theta)

    # Define I-axis limits for the histogram based on rotated I data.
    xlims = [np.min(ig_new), np.max(ie_new)]

    # Compute histograms for rotated I data.
    ng, binsg = np.histogram(ig_new, bins=numbins, range=xlims)
    ne, _ = np.histogram(ie_new, bins=numbins, range=xlims)

    # Compute the cumulative contrast between the histograms.
    contrast = np.abs((np.cumsum(ng) - np.cumsum(ne)) / (0.5 * np.sum(ng) + 0.5 * np.sum(ne)))
    tind = contrast.argmax()
    threshold = binsg[tind]
    fid = contrast[tind]

    return fid, threshold, theta