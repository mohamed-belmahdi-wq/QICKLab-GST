"""
fit_tools.py

This wraps scipy optimization tools to fit lab data against mathematical models.

Dependencies:
    - fit_functions, iminuit, matplotlib, numpy, scipy, sklearn, utils

Usage:
    Import the module and use the functions such as fit_t1, fit_t1_IQ, t2_fit, fit_lorentzian, fit_lorentzian_IQ and others as needed.

Theme of this file:
This file contains fitting logic. If you want to draw plots, please go to src/qicklab/analysis/plotting. For experimental run sequences, please go to src/qicklab/hardware/programs.
"""

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit
from scipy import optimize

from sklearn.mixture import GaussianMixture
from sklearn import preprocessing
from iminuit import Minuit

from ...utils.ana_utils import max_offset_difference_with_x
from .fit_functions import exponential, exponential_3param, lorentzian, cosine, allan_deviation_model

def fit_t1(signal, delay_times, iminuit_fit_instead = False, y_errs=None):
    """
        Fit T1 relaxation using either:
           - SciPy curve_fit (TRF)  [default]
           - iminuit chi^2 / LSQ minimization [if iminuit_fit_instead=True].
             y_errs used here as per-point errors in the T1 curve.

        Curvefit uses the four paramter model:
            y = a * exp(- (x - b) / c) + d

        Minuit uses the three-parameter model:
            y = d + a * (1 - exp(-x / c))

        Returns:
            T1_est, T1_err, fitted_curve
    """
    if iminuit_fit_instead:
        # ---------------- choose signal (same logic we were using before) ----------------
        signal = np.asarray(signal, float)
        t = np.asarray(delay_times, float)

        # ---- sort by time ----
        order = np.argsort(t)
        t = t[order]
        signal = signal[order]
        if y_errs is not None:
            sigma = np.asarray(y_errs, float)[order]
            # print(sigma)

        # ---------------- initial guesses ----------------
        sig_min = float(np.min(signal))
        sig_max = float(np.max(signal))

        d_guess = float(signal[0])  # value at t=0
        a_guess = float(sig_max - sig_min)  # amplitude (can be +/-), this sign decides if the data rises or decays
        if a_guess == 0.0:  # if the signal is extremely flat or constant
            a_guess = float(np.ptp(signal) or 1.0)  # peak-to-peak amplitude. If that number is zero, uses 1 instead.

        span = max(float(t[-1] - t[0]), 1e-3)
        c_guess = max(span / 3.0, 1e-3)  # T1 ~ span/3, and we set a floor of 1e-3 to make sure T>0

        # ---------------- chi^2 function ----------------
        if y_errs is not None:
            # Handle zero or negative uncertainties
            if np.any(sigma > 0):  # Look at only the positive sigmas, and use their median.
                med_pos = np.median(sigma[sigma > 0])
                sigma = np.where(sigma <= 0, med_pos, sigma)  # replaces zeros, negative sigmas, NaNs
            else:
                raise ValueError("y_errs must contain at least one positive value if y_errs is not set to None.")

            def chi2(a, c, d):
                model = exponential_3param(t, a, c, d)
                r = (signal - model) / sigma
                return np.sum(r * r)

            minimizer_func = chi2

        else:
            def lsquares(a, c, d):
                model = exponential_3param(t, a, c, d)
                r = signal - model
                return np.sum(r * r)

            minimizer_func = lsquares

        # ---------------- run Minuit ----------------
        m = Minuit(minimizer_func, a=a_guess, c=c_guess, d=d_guess)

        m.errordef = Minuit.LEAST_SQUARES

        # limits: we enforce c>0 (for a positive T1 value) and limit it to reasonable values relative to the time window
        T1_min = max(span / 50.0, 1e-3)
        T1_max = span * 20.0

        m.limits["c"] = (T1_min, T1_max)

        # run minimization
        m.migrad()

        # try one more time if we get invalid results
        if not m.valid:  # If not valid, we try again with opposite a
            m.values["a"] = -a_guess
            m.migrad()

        m.hesse()  # computes the covariance matrix after minimization

        # ---------------- we extract the results ----------------
        a_fit = m.values["a"]
        c_fit = m.values["c"]  # T1
        d_fit = m.values["d"]

        # ---------------------- T1 uncertainty from covariance matrix or MINOS ----------------------
        cov = m.covariance
        T1_err = np.nan

        # use_minos False -> uses HESSE, use_minos = True -> uses MINOS
        use_minos = False # the two err calc options are HESSE or MINOS methods, use this flag to choose.

        if not use_minos:
            # =============== HESSE BRANCH ===============
            if cov is not None and m.valid and m.fmin.has_accurate_covar and m.fmin.has_posdef_covar:
                try:
                    var_c = cov["c", "c"]
                except Exception:
                    params = list(m.parameters)
                    if "c" in params:
                        idx = params.index("c")
                        var_c = cov[idx, idx]
                    else:
                        var_c = None

                if var_c is not None and var_c > 0 and np.isfinite(var_c):
                    T1_err = float(np.sqrt(var_c))
            # else: T1_err stays nan
        else:
            print('Used MINOS instead of default HESSE to calc T1 error.')
            # =============== MINOS BRANCH ===============
            try:
                m.minos("c")  # run profile scan for parameter 'c'
                me = m.merrors.get("c", None)

                if me is not None and me.is_valid:
                    # MINOS gives asymmetric errors
                    err_plus = abs(me.upper)
                    err_minus = abs(me.lower)
                    T1_err = 0.5 * (err_plus + err_minus)
            except Exception:
                T1_err = np.nan

        T1_est = float(c_fit)  # out T1 result
        fit_curve_sorted = exponential_3param(t, a_fit, c_fit,d_fit)

        # if you care about original order, unsort here:
        inv_order = np.argsort(order)
        fit_curve = fit_curve_sorted[inv_order] # putting it back to the original order (should be sorted nonetheless, but this is done to be 100% consistent w original order)

        return T1_est, T1_err, fit_curve
    else:
        # Initial guess for parameters: amplitude (a), time shift (b), decay constant (c), baseline (d)
        q1_a_guess = np.max(signal) - np.min(signal)
        q1_b_guess = 0
        q1_c_guess = (delay_times[-1] - delay_times[0]) / 5
        q1_d_guess = np.min(signal)
        q1_guess = [q1_a_guess, q1_b_guess, q1_c_guess, q1_d_guess]

        # Define bounds: T1 (c) must be positive, amplitude (a) can be any value.
        lower_bounds = [-np.inf, -np.inf, 0, -np.inf]
        upper_bounds = [np.inf, np.inf, np.inf, np.inf]   # No upper bound on parameters

        # Fit the exponential function to the data
        q1_popt, q1_pcov = curve_fit(exponential, delay_times, signal,
            p0=q1_guess, bounds=(lower_bounds, upper_bounds), method='trf', maxfev=10000)

        # # Generate the fitted exponential curve
        # fit_exponential = exponential(delay_times, *q1_popt)

        # Extract T1 (decay constant) and its error
        T1_est = q1_popt[2]
        T1_err = np.sqrt(q1_pcov[2][2]) if q1_pcov[2][2] >= 0 else float('inf')

        return T1_est, T1_err, exponential(delay_times, *q1_popt)

def fit_t1_IQ(I, Q, delay_times, signal='None'):
    """
    Fit an exponential decay curve to I and Q signal data to estimate the T1 decay constant.

    The function selects a signal based on the provided indicator or based on the
    magnitude of signal change if 'None' is passed. It then fits the exponential model
    to the chosen signal.

    Parameters:
        I (array_like): In-phase signal data.
        Q (array_like): Quadrature signal data.
        delay_times (array_like): Array of delay times corresponding to the measurements.
        signal (str): Signal indicator ('I', 'Q', or 'None'). If 'None', the signal with the larger
                      overall amplitude change is used.
        return_everything (bool): If True, returns the complete fitted exponential curve along with the
                                  decay constant, error, and signal indicator used. Otherwise, only the
                                  decay constant and its error are returned.

    Returns:
        tuple: If return_everything is False:
                   (T1_est, T1_err)
               If return_everything is True:
                   (q1_fit_exponential, T1_err, T1_est, plot_sig)
               where:
                   T1_est (float): Estimated decay constant.
                   T1_err (float): Error associated with the decay constant.
                   q1_fit_exponential (array_like): Fitted exponential curve.
                   plot_sig (str): Indicator of which signal was used ('I' or 'Q').
    """
    if 'I' in signal:
        signal_data = I
        plot_sig = 'I'
    elif 'Q' in signal:
        signal_data = Q
        plot_sig = 'Q'
    else:
        # Determine which signal has a larger overall change
        if abs(I[-1] - I[0]) > abs(Q[-1] - Q[0]):
            signal_data = I
            plot_sig = 'I'
        else:
            signal_data = Q
            plot_sig = 'Q'

    return fit_t1(signal_data, delay_times), plot_sig

def t2_fit( x_data, I, Q, verbose = False, guess=None, plot=False):
    #fitting code adapted from https://github.com/qua-platform/py-qua-tools/blob/37c741ade5a8f91888419c6fd23fd34e14372b06/qualang_tools/plot/fitting.py

    if abs(I[-1] - I[0]) > abs(Q[-1] - Q[0]):
        y_data = I
        plot_sig = 'I'
    else:
        y_data = Q
        plot_sig = 'Q'

    # Normalizing the vectors
    xn = preprocessing.normalize([x_data], return_norm=True)
    yn = preprocessing.normalize([y_data], return_norm=True)
    x = xn[0][0]
    y = yn[0][0]
    x_normal = xn[1][0]
    y_normal = yn[1][0]

    # Compute the FFT for guessing the frequency
    fft = np.fft.fft(y)
    f = np.fft.fftfreq(len(x))
    # Take the positive part only
    fft = fft[1: len(f) // 2]
    f = f[1: len(f) // 2]
    # Remove the DC peak if there is one
    if (np.abs(fft)[1:] - np.abs(fft)[:-1] > 0).any():
        first_read_data_ind = np.where(np.abs(fft)[1:] - np.abs(fft)[:-1] > 0)[0][0]  # away from the DC peak
        fft = fft[first_read_data_ind:]
        f = f[first_read_data_ind:]

    # Finding a guess for the frequency
    out_freq = f[np.argmax(np.abs(fft))]
    guess_freq = out_freq / (x[1] - x[0])

    # The period is 1 / guess_freq --> number of oscillations --> peaks decay to get guess_T2
    period = int(np.ceil(1 / out_freq))
    peaks = (
            np.array([np.std(y[i * period: (i + 1) * period]) for i in range(round(len(y) / period))]) * np.sqrt(
        2) * 2
    )

    # Finding a guess for the decay (slope of log(peaks))
    if len(peaks) > 1:
        guess_T2 = -1 / ((np.log(peaks)[-1] - np.log(peaks)[0]) / (period * (len(peaks) - 1))) * (x[1] - x[0])
    else:
        guess_T2 = 100 / x_normal

    # Finding a guess for the offsets
    initial_offset = np.mean(y[:period])
    final_offset = np.mean(y[-period:])

    # Finding a guess for the phase
    guess_phase = np.angle(fft[np.argmax(np.abs(fft))]) - guess_freq * 2 * np.pi * x[0]

    # Check user guess
    if guess is not None:
        for key in guess.keys():
            if key == "f":
                guess_freq = float(guess[key]) * x_normal
            elif key == "phase":
                guess_phase = float(guess[key])
            elif key == "T2":
                guess_T2 = float(guess[key]) * x_normal
            elif key == "amp":
                peaks[0] = float(guess[key]) / y_normal
            elif key == "initial_offset":
                initial_offset = float(guess[key]) / y_normal
            elif key == "final_offset":
                final_offset = float(guess[key]) / y_normal
            else:
                raise Exception(
                    f"The key '{key}' specified in 'guess' does not match a fitting parameters for this function."
                )

    # Print the initial guess if verbose=True
    if verbose:
        print(
            f"Initial guess:\n"
            f" f = {guess_freq / x_normal:.3f}, \n"
            f" phase = {guess_phase:.3f}, \n"
            f" T2 = {guess_T2 * x_normal:.3f}, \n"
            f" amp = {peaks[0] * y_normal:.3f}, \n"
            f" initial offset = {initial_offset * y_normal:.3f}, \n"
            f" final_offset = {final_offset * y_normal:.3f}"
        )

    # Fitting function
    def func(x_var, a0, a1, a2, a3, a4, a5):
        return final_offset * a4 * (1 - np.exp(-x_var / (guess_T2 * a1))) + peaks[0] / 2 * a2 * (
                np.exp(-x_var / (guess_T2 * a1))
                * (a5 * initial_offset / peaks[0] * 2 + np.cos(2 * np.pi * a0 * guess_freq * x + a3))
        )

    def fit_type(x_var, a):
        return func(x_var, a[0], a[1], a[2], a[3], a[4], a[5])

    popt, pcov = optimize.curve_fit(
        func,
        x,
        y,
        p0=[1, 1, 1, guess_phase, 1, 1],
    )

    perr = np.sqrt(np.diag(pcov))

    # Output the fitting function and its parameters
    out = {
        "fit_func": lambda x_var: fit_type(x_var / x_normal, popt) * y_normal,
        "f": [popt[0] * guess_freq / x_normal, perr[0] * guess_freq / x_normal],
        "phase": [popt[3] % (2 * np.pi), perr[3] % (2 * np.pi)],
        "T2": [(guess_T2 * popt[1]) * x_normal, perr[1] * guess_T2 * x_normal],
        "amp": [peaks[0] * popt[2] * y_normal, perr[2] * peaks[0] * y_normal],
        "initial_offset": [
            popt[5] * initial_offset * y_normal,
            perr[5] * initial_offset * y_normal,
        ],
        "final_offset": [
            final_offset * popt[4] * y_normal,
            perr[4] * final_offset * y_normal,
        ],
    }
    # Print the fitting results if verbose=True
    if verbose:
        print(
            f"Fitting results:\n"
            f" f = {out['f'][0] * 1000:.3f} +/- {out['f'][1] * 1000:.3f} MHz, \n"
            f" phase = {out['phase'][0]:.3f} +/- {out['phase'][1]:.3f} rad, \n"
            f" T2 = {out['T2'][0]:.2f} +/- {out['T2'][1]:.3f} ns, \n"
            f" amp = {out['amp'][0]:.2f} +/- {out['amp'][1]:.3f} a.u., \n"
            f" initial offset = {out['initial_offset'][0]:.2f} +/- {out['initial_offset'][1]:.3f}, \n"
            f" final_offset = {out['final_offset'][0]:.2f} +/- {out['final_offset'][1]:.3f} a.u."
        )
    # Plot the data and the fitting function if plot=True
    if plot:
        plt.plot(x_data, fit_type(x, popt) * y_normal)
        plt.plot(
            x_data,
            y_data,
            ".",
            label=f"T2  = {out['T2'][0]:.1f} +/- {out['T2'][1]:.1f}ns \n f = {out['f'][0] * 1000:.3f} +/- {out['f'][1] * 1000:.3f} MHz",
        )
        plt.legend(loc="upper right")
    t2r_est = out['T2'][0] #in ns
    t2r_err = out['T2'][1] #in ns
    return fit_type(x, popt) * y_normal, t2r_est, t2r_err, plot_sig

def fit_lorentzian(signal, freqs, freq_q):
    # Initial guesses for whatever signal channel
    initial_guess = [freq_q, 1, np.max(signal), np.min(signal)]

    # First round of fits (to get rough estimates)
    params, _ = curve_fit(lorentzian, freqs, signal, p0=initial_guess)

    # Use these fits to refine guesses
    x_max_diff, max_diff = max_offset_difference_with_x(freqs, signal, params[3])
    initial_guess = [x_max_diff, 1, np.max(signal), np.min(signal)]

    # Second (refined) round of fits, this time capturing the covariance matrices
    params, cov = curve_fit(lorentzian, freqs, signal, p0=initial_guess)

    # Create the fitted curves
    fit = lorentzian(freqs, *params)

    # Calculate errors from the covariance matrices
    fit_err = np.sqrt(np.diag(cov))[0]

    # Extract fitted means and FWHM (assuming params[0] is the mean and params[1] relates to the width)
    mean = params[0]
    fwhm = 2 * params[1]

    # Calculate the amplitude differences from the fitted curves
    amp_fit = abs(np.max(fit) - np.min(fit))

    return mean, fit_err, fwhm, fit, amp_fit

def fit_lorentzian_IQ(I, Q, freqs, metric_freq, signal='None', verbose=False):
    """
    Perform Lorentzian fits on I and Q signals over frequency.

    This function fits Lorentzian curves to both I and Q data in two rounds:
    an initial rough fit and a refined fit. The best-fit curve is chosen based on
    the amplitude difference of the fitted curves.

    Parameters:
        I (array_like): In-phase signal data.
        Q (array_like): Quadrature signal data.
        freqs (array_like): Frequency values corresponding to the signals.
        metric_freq (float): Frequency value used as an initial estimate (typically the frequency where I is maximized).
        signal (str): Signal indicator ('I', 'Q', or 'None'). If 'None', the function selects the curve
                      with the larger amplitude difference.
        verbose (bool): If True, prints error messages and additional debugging information.

    Returns:
        tuple:
            (mean_I, mean_Q, I_fit, Q_fit, largest_amp_curve_mean, largest_amp_curve_fwhm, fit_err)
            where:
                - mean_I (float): Fitted center frequency for I.
                - mean_Q (float): Fitted center frequency for Q.
                - I_fit (array_like): Fitted Lorentzian curve for I.
                - Q_fit (array_like): Fitted Lorentzian curve for Q.
                - largest_amp_curve_mean (float): Center frequency of the curve with the largest amplitude difference.
                - largest_amp_curve_fwhm (float): Full width at half maximum (FWHM) of the chosen curve.
                - fit_err (float): Fitting error for the chosen curve's center frequency.
        If an error occurs during the fit, returns a tuple of None values.
    """
    try:
        mean_I, fit_err_I, fwhm_I, I_fit, amp_I_fit = fit_lorentzian(I, freqs, metric_freq)
        mean_Q, fit_err_Q, fwhm_Q, Q_fit, amp_Q_fit = fit_lorentzian(Q, freqs, metric_freq)

        # Choose which curve to report based on the signal indicator or amplitude difference
        if 'None' in signal:
            if amp_I_fit > amp_Q_fit:
                largest_amp_curve_mean = mean_I
                largest_amp_curve_fwhm = fwhm_I
                fit_err = fit_err_I[0]
            else:
                largest_amp_curve_mean = mean_Q
                largest_amp_curve_fwhm = fwhm_Q
                fit_err = fit_err_Q[0]
        elif 'I' in signal:
            largest_amp_curve_mean = mean_I
            largest_amp_curve_fwhm = fwhm_I
            fit_err = fit_err_I[0]
        elif 'Q' in signal:
            largest_amp_curve_mean = mean_Q
            largest_amp_curve_fwhm = fwhm_Q
            fit_err = fit_err_Q[0]
        else:
            if verbose: print('Invalid signal passed, please choose "I", "Q", or "None".')
            return None, None, None, None, None

        return I_fit, Q_fit, largest_amp_curve_mean, largest_amp_curve_fwhm, fit_err

    except Exception as e:
        if verbose: print("Error during Lorentzian fit:", e)
        return None, None, None, None, None

def get_lorentzian_fits(I, Q, freqs, verbose=False):
    """
    Perform Lorentzian fits on I and Q data based on frequency values and choose the best fit.

    This is a wrapper around the 'fit_lorenzian' function that selects the metric frequency
    based on the maximum value in the I data.

    Parameters:
        I (array_like): In-phase signal data.
        Q (array_like): Quadrature signal data.
        freqs (array_like): Array of frequency values.
        verbose (bool): If True, prints additional debugging information.

    Returns:
        tuple: (largest_amp_curve_mean, I_fit, Q_fit, fit_err) where:
            - largest_amp_curve_mean (float): Center frequency of the curve with the largest amplitude difference.
            - I_fit (array_like): Fitted Lorentzian curve for I.
            - Q_fit (array_like): Fitted Lorentzian curve for Q.
            - fit_err (float): Fitting error for the chosen curve's center frequency.
    """
    freqs = np.array(freqs)
    metric_freq = freqs[np.argmax(I)]

    I_fit, Q_fit, largest_amp_curve_mean, largest_amp_curve_fwhm, fit_err = fit_lorentzian_IQ(
        I, Q, freqs, metric_freq, verbose=verbose)

    return I_fit, Q_fit, largest_amp_curve_mean, largest_amp_curve_fwhm, fit_err

def fit_amp_rabi(signal, I, Q, amplitude_data, gains):
    try:
        q1_a_guess_I = (np.max(I) - np.min(I)) / 2
        q1_d_guess_I = np.mean(I)
        q1_a_guess_Q = (np.max(Q) - np.min(Q)) / 2
        q1_d_guess_Q = np.mean(Q)
        q1_b_guess = 1 / gains[-1]
        q1_c_guess = 0

        q1_guess_I = [q1_a_guess_I, q1_b_guess, q1_c_guess, q1_d_guess_I]
        q1_popt_I, q1_pcov_I = curve_fit(cosine, gains, I, maxfev=100000, p0=q1_guess_I)
        q1_fit_cosine_I = cosine(gains, *q1_popt_I)

        q1_guess_Q = [q1_a_guess_Q, q1_b_guess, q1_c_guess, q1_d_guess_Q]
        q1_popt_Q, q1_pcov_Q = curve_fit(cosine, gains, Q, maxfev=100000, p0=q1_guess_Q)
        q1_fit_cosine_Q = cosine(gains, *q1_popt_Q)

        first_three_avg_I = np.mean(q1_fit_cosine_I[:3])
        last_three_avg_I = np.mean(q1_fit_cosine_I[-3:])
        first_three_avg_Q = np.mean(q1_fit_cosine_Q[:3])
        last_three_avg_Q = np.mean(q1_fit_cosine_Q[-3:])

        best_signal_fit = None
        pi_amp = None
        if 'Q' in signal:
            best_signal_fit = q1_fit_cosine_Q
            # figure out if you should take the min or the max value of the fit to say where pi_amp should be
            if last_three_avg_Q > first_three_avg_Q:
                pi_amp = gains[np.argmax(best_signal_fit)]
            else:
                pi_amp = gains[np.argmin(best_signal_fit)]
        if 'I' in signal:
            best_signal_fit = q1_fit_cosine_I
            # figure out if you should take the min or the max value of the fit to say where pi_amp should be
            if last_three_avg_I > first_three_avg_I:
                pi_amp = gains[np.argmax(best_signal_fit)]
            else:
                pi_amp = gains[np.argmin(best_signal_fit)]
        if 'None' in signal:
            # choose the best signal depending on which has a larger magnitude
            if abs(first_three_avg_Q - last_three_avg_Q) > abs(first_three_avg_I - last_three_avg_I):
                best_signal_fit = q1_fit_cosine_Q
                # figure out if you should take the min or the max value of the fit to say where pi_amp should be
                if last_three_avg_Q > first_three_avg_Q:
                    pi_amp = gains[np.argmax(best_signal_fit)]
                else:
                    pi_amp = gains[np.argmin(best_signal_fit)]
            else:
                best_signal_fit = q1_fit_cosine_I
                # figure out if you should take the min or the max value of the fit to say where pi_amp should be
                if last_three_avg_I > first_three_avg_I:
                    pi_amp = gains[np.argmax(best_signal_fit)]
                else:
                    pi_amp = gains[np.argmin(best_signal_fit)]
        else:
            print('Invalid signal passed, please do I Q or None')

        # ------------------------------- Calculating the magnitude (signal amplitude) --------------------------------------

        # Fit the amplitude data with the cosine function
        # Define initial guesses based on the amplitude_data characteristics.
        a_guess_amp = (np.max(amplitude_data) - np.min(amplitude_data)) / 2
        d_guess_amp = np.mean(amplitude_data)
        b_guess_amp = 1 / gains[-1]
        c_guess_amp = 0

        amp_guess = [a_guess_amp, b_guess_amp, c_guess_amp, d_guess_amp]
        amp_popt, amp_pcov = curve_fit(cosine, gains, amplitude_data, maxfev=100000, p0=amp_guess)
        amplitude_fit = cosine(gains, *amp_popt)

        #  Extract the amplitude parameter A (signal amplitude value) directly
        A_amplitude = amp_popt[0]
        amp_perr = np.sqrt(np.diag(amp_pcov))
        A_amplitude_err = amp_perr[0] # error of the amplitude value

        return pi_amp, best_signal_fit, q1_fit_cosine_I, q1_fit_cosine_Q, A_amplitude, A_amplitude_err, amplitude_fit
    except Exception as e:
        print("Error fitting cosine:", e)



def ssf_fit_two_gaussians_midpoint(ig_new: np.ndarray, ie_new: np.ndarray):
        """
        Fits a two component GMM (double gaussian) to all shots (ig_new + ie_new)from an ssf file
        and chooses the threshold as the midpoint between the two component means.

        ig_new is the rotated I data for the ground state in a g-e SSF measurement.
        ie_new is the rotated I data for the first excited state in a g-e SSF measurement.        

        Returns
        -------
        thresh           : (mu_g + mu_e) / 2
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

        # Mid-point threshold
        threshold = 0.5 * (mu_g + mu_e)

        return threshold, means, sigmas, weights, ground_idx, excited_idx


def find_circle(x, y):
    ## function from scresonators package
    """Given a set of x,y data return a circle that fits data using LeastSquares Circle Fit Randy Bullock (2017)

    Args:
        x: Array of x position of data in complex plane (real)
        y: Array of y position of data in complex plane (imaginary)

    Returns:
        x (matrix1) and y (matrix2) center coordinates of the circle, and the radius of the circle "R"
    """
    N = 0
    xavg = 0
    yavg = 0
    for i in range(0, len(x)):
        N = N + 1
        xavg = xavg + x[i]
    for i in range(0, len(y)):
        yavg = yavg + y[i]

    xavg = xavg / N
    yavg = yavg / N

    xnew = []
    ynew = []
    Suu = 0
    Svv = 0
    for i in range(0, len(x)):
        xnew.append(x[i] - xavg)
        Suu = Suu + (x[i] - xavg) * (x[i] - xavg)
    for i in range(0, len(y)):
        ynew.append(y[i] - yavg)
        Svv = Svv + (y[i] - yavg) * (y[i] - yavg)

    Suv = 0
    Suuu = 0
    Svvv = 0
    Suvv = 0
    Svuu = 0
    for i in range(0, len(xnew)):
        Suv = Suv + xnew[i] * ynew[i]
        Suuu = Suuu + xnew[i] * xnew[i] * xnew[i]
        Svvv = Svvv + ynew[i] * ynew[i] * ynew[i]
        Suvv = Suvv + xnew[i] * ynew[i] * ynew[i]
        Svuu = Svuu + ynew[i] * xnew[i] * xnew[i]
    Suv2 = Suv

    matrix1 = 0.5 * (Suuu + Suvv)
    matrix2 = 0.5 * (Svvv + Svuu)

    # row reduction for row 1
    Suv = Suv / Suu
    matrix1 = matrix1 / Suu

    # row subtraction for row 2 by row 1
    Svv = Svv - (Suv * Suv2)
    matrix2 = matrix2 - (Suv2 * matrix1)

    # row reduction for row 2
    matrix2 = matrix2 / Svv

    # row subtraction for row 1 by row 2
    matrix1 = matrix1 - (Suv * matrix2)

    # at this point matrix1 is x_c and matrix2 is y_c
    alpha = (matrix1 * matrix1) + (matrix2 * matrix2) + (Suu + Svv) / N
    R = alpha ** (0.5)

    matrix1 = matrix1 + xavg
    matrix2 = matrix2 + yavg

    return matrix1, matrix2, R




