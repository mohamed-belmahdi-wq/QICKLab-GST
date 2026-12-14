"""
stark_plotting.py

This draws plots that show how the qubit frequency moves depending on the number of photons in the cavity.

Dependencies:
    - matplotlib

Usage:
    Import the module and use the functions such as plot_stark_simple as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import matplotlib.pyplot as plt

def plot_stark_simple(gains, freqs, p_excited, title=None, ax=None):
    if title is not None and not isinstance(title, str):
        raise TypeError("'title' must be a string if provided.")

    if ax is None: fig, ax = plt.subplots(2,1, layout='constrained')
    else: fig = None
    ax[0].plot(gains, p_excited)
    ax[0].set_xlabel('stark gain [a.u.]')
    ax[0].set_ylabel('P(e)')

    ax[1].plot(freqs, p_excited)
    ax[1].set_xlabel('stark shift [MHz]')
    ax[1].set_ylabel('P(e)')

    if title is not None: fig.suptitle(title)
    return fig, ax
