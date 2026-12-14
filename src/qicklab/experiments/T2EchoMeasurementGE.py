"""
T2EchoMeasurementGE.py

This manages the high-level loop for running a Hahn Echo experiment. It tracks the T2 coherence time on the g-e transition.

Dependencies:
    - BaseQubitExperiment, analysis, hardware

Usage:
    Import the module and use the functions such as T2EchoMeasurementGE, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.T2EchoGEProgram import T2EchoGEProgram
from ..analysis.plotting.live_plotting import live_plotting_T2E
from ..analysis.plotting.t2_plotting import plot_t2_results_individually
from ..analysis.fit_tools.fit_tools import t2_fit
from .BaseQubitExperiment import BaseQubitExperiment
class T2EchoMeasurementGE(BaseQubitExperiment):
    """
    Spin-echo (T2) coherence measurement on the |g>-->|e> transition. Applies a pi/2-pi-pi/2
    pulse sequence with varying delays to refocus low-frequency noise and measure the
    qubit's dephasing time. Acquires I/Q data vs. total delay, optionally fits the decay
    to extract T2 and its uncertainty, and can plot the results.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling T2EchoMeasurementGE.

    Optional flags (set via `set_opt_flags`):
        - thresholding (bool, default False): apply readout thresholding during acquisition.

    run() returns:
        - t2e_est (float or None): fitted T2 echo time if `fit_data=True`, else None.
        - t2e_err (float or None): uncertainty of fitted T2 if `fit_data=True`, else None.
        - I, Q (np.ndarray): averaged I/Q data over delay times.
        - delay_times (np.ndarray): total delays (wait1 + wait2) used in the echo sequence.
        - fit (np.ndarray or None): exponential decay fit curve if `fit_data=True`, else None.
        - config (dict): experiment configuration used.
    """
    expt_name = "SpinEcho_ge"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"SpinEcho_ge"}

        self.validate_expt_name(allowed_expt_names)

        thresholding, = self.set_opt_flags("thresholding")  # do not erase the comma, this is to unpack the tuple

        echo = T2EchoGEProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'],
                               cfg=self.config)
        # for live plotting open http://localhost:8097/ on firefox
        if self.live_plot:
            I, Q, delay_times = live_plotting_T2E(echo, thresholding)
        else:
            if thresholding:
                iq_list = echo.acquire(self.system_config['soc'], soft_avgs=self.config['rounds'],
                                       threshold=self.system_config['readout_cfg']["threshold"],
                                       angle=self.system_config['readout_cfg']["ro_phase"], progress=self.qick_verbose)
            else:
                iq_list = echo.acquire(self.system_config['soc'], soft_avgs=self.config['rounds'], progress=self.qick_verbose)

            I = iq_list[self.QubitIndex][0, :, 0]
            Q = iq_list[self.QubitIndex][0, :, 1]
            delay_times1 = echo.get_time_param('wait1', "t", as_array=True)
            delay_times2 = echo.get_time_param('wait2', "t", as_array=True)
            delay_times = delay_times1 + delay_times2

        if self.fit_data:
            fit, t2e_est, t2e_err, plot_sig = t2_fit(delay_times, I, Q)
        else:
            fit, t2e_est, t2e_err, plot_sig = None, None, None, None

        if self.save_figs:
            plot_t2_results_individually(I, Q, delay_times, t2e_est, t2e_err, self.round_num, plot_sig, config=self.config, fig_quality=100,
                                         qubit_index=self.QubitIndex, fit = fit, outer_folder=self.outerFolder, expt_name=self.expt_name,
                                         plot_fit=True, save_figs=self.save_figs)

        results_dictionary = {"t2e_est": t2e_est, "t2e_err": t2e_err, "I": I, "Q": Q, "delay_times": delay_times,
                              "fit": fit}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary
