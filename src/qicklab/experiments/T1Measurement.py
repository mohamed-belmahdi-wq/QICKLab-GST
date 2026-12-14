"""
T1Measurement.py

This is the primary script used to manage standard T1 tests. It runs the sequence, logs the data, and returns the T1 decay metric.

Dependencies:
    - analysis, hardware

Usage:
    Import the module and use the functions such as T1Measurement, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..analysis.fit_tools.fit_tools import fit_t1_IQ
from ..hardware.programs.T1GEProgram import T1GEProgram
from ..hardware.programs.T1EFProgram import T1EFProgram
from ..hardware.programs.T1FGProgram import T1FGProgram
from ..analysis.plotting.live_plotting import live_plotting_T1
from ..analysis.plotting.t1_plotting import plot_t1_results_individually
from ..analysis.fit_tools import fit_t1_IQ
from .. import BaseQubitExperiment

class T1Measurement(BaseQubitExperiment):
    """
    General T1 relaxation measurement for different qubit energy transitions.
    Supports |g>-->|e>, |e>-->|f>, and |g>-->|f>. The user must select one by passing the correct 'expt_name'.
    The experiment excites the qubit into the higher state of the chosen transition, waits for varying delays,
    and measures I/Q response to track the decay. Optionally fits the decay to extract T1 values and uncertainties.

    This class inherits its parameters from BaseQubitExperiment, where they are
    initialized; defaults are set there, and any parameters you wish to change
    must be passed explicitly when calling T1Measurement.

    Optional flags (set via `set_opt_flags`):
        - thresholding (bool, default False): apply readout thresholding during acquisition.
        - save_shots (bool, default True): if True, return raw single-shot I/Q data.
        - fit_data (bool, default True): if True, fit decay to an exponential and return T1 estimates.

    run() returns:
        - I, Q (np.ndarray): averaged I/Q decay data (unless `save_shots=True`).
        - Ishots, Qshots (np.ndarray, optional): raw single-shot I/Q data if `save_shots=True`.
        - delay_times (np.ndarray): wait times used for the decay curve.
        - T1_est (float, optional): fitted T1 time if `fit_data=True`.
        - T1_err (float, optional): uncertainty of the fitted T1 if `fit_data=True`.
        - q_fit_exponential (np.ndarray, optional): fitted exponential decay curve if `fit_data=True`.
        - config (dict): experiment configuration used.
    """
    expt_name = "T1" # default; # intentionally invalid until user overrides to t1_ge/t1_ef/t1_fg
    required_exp_keys = []
    optional_exp_keys = ["save_shots", "fit_data"] # thresholding is another option, but the default is False (not present in optional_exp_keys, see set_opt_flags)

    def run(self):
        thresholding, save_shots, fit_data = self.set_opt_flags("thresholding", "save_shots", "fit_data")

        allowed_expt_names = {"T1_ge", "T1_eg", "T1_ef", "T1_fe","T1_fg", "T1_gf"}

        self.validate_expt_name(allowed_expt_names)

        if 'fg' in self.expt_name or 'gf' in self.expt_name:
            t1 = T1FGProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'], cfg=self.config)
            energy_transition = "gf"
        elif 'fe' in self.expt_name or 'ef' in self.expt_name:
            t1 = T1EFProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'], cfg=self.config)
            energy_transition = "ef"
        elif 'ge' in self.expt_name or 'eg' in self.expt_name:
            t1 = T1GEProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'],
                             cfg=self.config)
            energy_transition = "ge"

        if self.live_plot:
            I, Q, delay_times = live_plotting_T1(self.QubitIndex, t1, self.thresholding, self.config, self.system_config)
        else:
            if thresholding:
                iq_list = t1.acquire(self.system_config['soc'], soft_avgs=self.config['rounds'],
                                           threshold=self.system_config['readout_cfg']["threshold"],
                                           angle=self.system_config['readout_cfg']["ro_phase"], progress=True)
            else:
                iq_list = t1.acquire(self.system_config['soc'], soft_avgs=self.config['rounds'], progress=True)
            I = iq_list[self.QubitIndex][0, :, 0]
            Q = iq_list[self.QubitIndex][0, :, 1]
            delay_times = t1.get_time_param('wait', "t", as_array=True)

        if fit_data:
            T1_est, T1_err, q_fit_exponential, plot_sig = fit_t1_IQ(I, Q, delay_times, signal=self.signal)
        else:
            T1_est, T1_err, q_fit_exponential, plot_sig = None, None, None, None

        if self.save_figs:
            plot_t1_results_individually(I, Q, delay_times, energy_transition = energy_transition, title_start='', t1_fit_curve=q_fit_exponential,
                                         T1_est=T1_est, T1_err=T1_err,
                                         plot_sig=plot_sig, qubit_index=self.QubitIndex, outer_folder=self.outerFolder,
                                         expt_name=self.expt_name, round_num=self.round_num,
                                         h5_filename=None, fig_quality=100, thresholding=False, plot_fit=False,
                                         save_figs=self.save_figs)

        if save_shots:
            raw_0 = t1.get_raw()  # I,Q data without normalizing to readout window, subtracting readout offset, or rotation/thresholding
            Ishots = raw_0[self.QubitIndex][:, :, 0, 0]
            Qshots = raw_0[self.QubitIndex][:, :, 0, 1]

            if fit_data:

                results_dictionary = {"T1_est": T1_est, "T1_err": T1_err, "Ishots": Ishots, "Qshots": Qshots,
                                      "delay_times": delay_times, "q_fit_exponential": q_fit_exponential}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"Ishots": Ishots, "Qshots": Qshots, "delay_times": delay_times}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
        else:
            if fit_data:
                results_dictionary = {"T1_est": T1_est, "T1_err": T1_err, "I": I, "Q": Q, "delay_times": delay_times,
                                      "q_fit_exponential": q_fit_exponential}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"I": I, "Q": Q, "delay_times": delay_times}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary


