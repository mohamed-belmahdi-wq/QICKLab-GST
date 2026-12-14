"""
fit_functions.py

This stores the mathematical equations used for fitting, such as Gaussians, Lorentzians, and Sine waves.

Dependencies:
    - numpy, scipy

Usage:
    Import the module and use the functions such as cosine, exponential, exponential_3param, lorentzian, allan_deviation_model and others as needed.

Theme of this file:
This file contains fitting logic. If you want to draw plots, please go to src/qicklab/analysis/plotting. For experimental run sequences, please go to src/qicklab/hardware/programs.
"""

import numpy as np
from scipy.special import digamma

def cosine( x, a, b, c, d):
    """
       Cosine function for curve fitting.
    """
    x = np.array(x)
    return a * np.cos(2. * np.pi * b * x - c * 2 * np.pi) + d

def exponential(x, a, b, c, d):
    """
    Exponential function for curve fitting.

    The model is defined as:
        y = a * exp(- (x - b) / c) + d

    Parameters:
        x (array_like): Independent variable.
        a (float): Amplitude.
        b (float): Time shift.
        c (float): Decay constant (must be > 0).
        d (float): Baseline offset.

    Returns:
        array_like: Calculated exponential function values.
    """
    return a * np.exp(- (x - b) / c) + d

def exponential_3param(x, a, c, d):
    """
    First-order exponential relaxation (or recovery) model. Re-parameterized to depend on three parameters (a, c, d)
    instead of 4, like exponential().

    This version has no time shift parameter (b).

        y(x) = d + a * (1 - exp(-x / c))

    Parameters:
        x (array_like): Independent variable.
        a (float): Amplitude (can be positive or negative).
        c (float): Decay constant (T1), must be > 0.
        d (float): Starting value at t = 0 (baseline).

    Returns:
        array_like: Evaluated model y(x).
    """
    return d + a * (1.0 - np.exp(-x / c))


def lorentzian(f, f0, gamma, A, B):
    """
    Lorentzian function used for curve fitting.

    The model is defined as:
        L(f) = A * gamma^2 / ((f - f0)^2 + gamma^2) + B

    Parameters:
        f (array_like): Frequency values.
        f0 (float): Center frequency.
        gamma (float): Half-width at half-maximum (HWHM).
        A (float): Amplitude scaling factor.
        B (float): Baseline offset.

    Returns:
        array_like: Calculated Lorentzian function values.
    """
    return A * gamma ** 2 / ((f - f0) ** 2 + gamma ** 2) + B

def allan_deviation_model(tau, h0, h_m1, h_m2, A, tau0):
    # White noise term: ~ tau^(-1/2)
    term_white = np.sqrt(h0 / 2) * tau**(-0.5)
    # Flicker noise (1/f noise) term: constant with tau
    term_flicker = np.sqrt(2 * np.log(2) * h_m1)
    # Random walk noise term: ~ tau^(1/2)
    term_randomwalk = np.sqrt((4 * np.pi**2 / 6) * h_m2) * tau**0.5
    # Lorentzian noise term (exponentially correlated noise)
    term_lorentz = np.sqrt(A * tau0 / tau * (4 * np.exp(-tau/tau0) - np.exp(-2*tau/tau0) - 3 + 2*tau/tau0))
    return term_white + term_flicker + term_randomwalk + term_lorentz

def duffing_oscillator_model(duffing_constant, anharmonicity, gain_sweep, detuning):
    ## detuning [MHz] is difference between stark tone frequency and qubit frequency
    ## anharmonicity [MHz]

    qu_freq = duffing_constant * (anharmonicity * np.square(gain_sweep)) / (detuning * (anharmonicity + detuning))
    return qu_freq

## function from scresonators package, least squares fit model for one cavity, dip-like S21
def min_one_Cavity_dip(parameter, x, data=None):
    Q = parameter['Q']
    Qc = parameter['Qc']
    w1 = parameter['w1']
    phi = parameter['phi']

    model = cavity_DCM(x, Q, Qc, w1,phi)
    real_model = model.real
    imag_model = model.imag
    real_data = data.real
    imag_data = data.imag

    resid_re = real_model - real_data
    resid_im = imag_model - imag_data
    return np.concatenate((resid_re,resid_im))

## diameter correction method fit function from scresonators package
def cavity_DCM(x, Q, Qc, w1, phi):
    return np.array(1-Q/Qc*np.exp(1j*phi)/(1 + 1j*(x-w1)/w1*2*Q))

## ideal resonator fit function from scresonators package
def one_cavity_peak_abs(x, Q, Qc, w1):
    return np.abs(Q/Qc/(1 + 1j*(x-w1)/w1*2*Q))

def freq_shift_from_TLS(temp_sweep, delta_TLS,freq0):
    hbar = 1.054 * 10e-34 ## planck constant [Js]
    k = 1.38 * 10e-23 ##boltzmann constant [J/K]
    omega = 2*np.pi * freq0 #angular frequency
    filling_factor = 1

    x = 0.5 + 1/(2j*np.pi) * hbar*omega/k*temp_sweep
    frac_freq = (filling_factor * delta_TLS)/np.pi * (np.real(digamma(x)) - np.log10(hbar*omega/(2*np.pi*k*temp_sweep)))
    return frac_freq