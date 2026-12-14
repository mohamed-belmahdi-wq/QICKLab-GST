"""
T1LongitudinalZenoMeasurementGE.py

This experiment performs repeat readouts during natural T1 relaxation to test the Quantum Zeno effect.

Dependencies:
    - analysis, hardware

Usage:
    Import the module and use the functions such as T1LongitudinalZenoMeasurementGE, run, relax_delay_check as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..analysis.fit_tools.fit_tools import fit_t1_IQ
from ..hardware.programs.T1LongitudinalZenoGEProgram import T1LongitudinalZenoGEProgram
from ..analysis.plotting.live_plotting import live_plotting_T1
from ..analysis.plotting.t1_plotting import plot_t1_results_individually
from ..analysis.fit_tools import fit_t1_IQ
from .. import BaseQubitExperiment

class T1LongitudinalZenoMeasurementGE(BaseQubitExperiment):
    """
    T1 relaxation measurement of the |g>-->|e> transition under a longitudinal
    Zeno drive. A weak continuous "Zeno" probe tone is applied on the resonator
    while measuring qubit relaxation, allowing study of quantum Zeno effects
    on decay dynamics. The experiment sweeps wait times between excitation
    and readout, collects I/Q data, and can optionally fit the decay to extract
    an effective T1.

    This class inherits its parameters from BaseQubitExperiment, where they are
    initialized; defaults are set there, and any parameters you wish to change
    must be passed explicitly when calling T1LongitudinalZenoMeasurementGE.

    Optional flags (set via `set_opt_flags`):
        - thresholding (bool, default False): apply readout thresholding during acquisition.
        - set_relax_delay (bool, default True): check or override the relaxation delay before measurement.
        - save_shots (bool, default True): if True, save and return all raw single-shot I/Q data.
        - fit_data (bool, default True): if True, fit relaxation curves to extract T1 and error bars.

    run(zeno_pulse_gain=0) returns:
        - I, Q (np.ndarray): averaged I/Q relaxation data (unless `save_shots=True`, in which case raw single-shot data is returned).
        - Ishots, Qshots (np.ndarray, optional): raw single-shot I/Q data if `save_shots=True`.
        - delay_times (np.ndarray): sweep of delay times used.
        - T1_est (float, optional): fitted T1 value if `fit_data=True`.
        - T1_err (float, optional): uncertainty of the fitted T1 if `fit_data=True`.
        - q1_fit_exponential (np.ndarray, optional): fitted exponential decay curve if `fit_data=True`.
        - config (dict): experiment configuration used.
    """
    expt_name = "length_rabi_ge_qze"  # >TODO<
    required_exp_keys = []
    optional_exp_keys = ["set_relax_delay", "save_shots", "fit_data"]

    def run(self, zeno_pulse_gain = 0):
        allowed_expt_names = {"length_rabi_ge_qze"} # >TODO<

        self.validate_expt_name(allowed_expt_names)

        thresholding, save_shots, fit_data, set_relax_delay = self.set_opt_flags("thresholding", "save_shots", "fit_data", "set_relax_delay") # return boolean flags

        self.zeno_pulse_gain = zeno_pulse_gain

        if set_relax_delay:
            self.relax_delay_check() # check if the user provided a compliant relax delay or default to 1000us

        self.setup_additional_channel_mask(mask_config_name='qze_mask')

        self.system_config['readout_cfg']['res_gain_qze'] = [0, 0, 0, 0, 0, 0, zeno_pulse_gain]
        self.system_config['readout_cfg']['res_gain_qze'][self.QubitIndex] = self.system_config['readout_cfg']['res_gain_ge'][self.QubitIndex]

        self.system_config['readout_cfg']['res_freq_qze'] = self.system_config['readout_cfg']['res_freq_ge']
        self.system_config['readout_cfg']['res_phase_qze'] = self.system_config['readout_cfg']['res_phase']

        self.system_config['qubit_cfg']['qubit_freq_ge_starked'] = self.system_config['qubit_cfg']['qubit_freq_ge_starked'][
            self.QubitIndex]

        if len(self.system_config['readout_cfg']['res_freq_qze']) < 7:  # otherise it keeps appending
            self.system_config['readout_cfg']['res_freq_qze'].append(self.system_config['readout_cfg']['res_freq_qze'][self.QubitIndex])
            self.system_config['readout_cfg']['res_phase_qze'].append(self.system_config['readout_cfg']['res_phase_qze'][self.QubitIndex])

        t1 = T1LongitudinalZenoGEProgram(self.system_config['soccfg'], reps=self.config['reps'], final_delay=self.config['relax_delay'], cfg=self.config)

        if self.live_plot:
            I, Q, delay_times = live_plotting_T1(t1, thresholding)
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
            T1_est, T1_err, q1_fit_exponential, plot_sig = fit_t1_IQ(I, Q, delay_times,  signal=self.signal)
            plot_t1_results_individually(I, Q, delay_times, energy_transition = "ge", title_start='Longitudinal Zeno', t1_fit_curve=q1_fit_exponential,
                                                 T1_est=T1_est,
                                                 T1_err=T1_err,
                                                 plot_sig=plot_sig, qubit_index=self.QubitIndex,
                                                 outer_folder=self.outerFolder,
                                                 expt_name=self.expt_name, round_num=self.round_num,
                                                 h5_filename=None, fig_quality=100, thresholding=False, plot_fit=True,
                                                 save_figs=self.save_figs)

        else:
            T1_est, T1_err, q1_fit_exponential, plot_sig  = None, None, None, None
            plot_t1_results_individually(I, Q, delay_times, energy_transition = "ge", title_start='Longitudinal Zeno', t1_fit_curve=q1_fit_exponential,
                                         T1_est=T1_est,
                                         T1_err=T1_err,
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
                                      "delay_times": delay_times, "q1_fit_exponential": q1_fit_exponential}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary
            else:
                results_dictionary = {"Ishots": Ishots, "Qshots": Qshots, "delay_times": delay_times}
                config_dictionary = {"config": self.config}
                return results_dictionary, config_dictionary

        if fit_data:
            results_dictionary = {"T1_est": T1_est, "T1_err": T1_err, "I": I, "Q": Q, "delay_times": delay_times,
                                  "q1_fit_exponential": q1_fit_exponential}
            config_dictionary = {"config": self.config}
            return results_dictionary, config_dictionary
        else:
            results_dictionary = {"I": I, "Q": Q, "delay_times": delay_times}
            config_dictionary = {"config": self.config}
            return results_dictionary, config_dictionary

    def relax_delay_check(self):
        exp_entries_to_modify = getattr(self, "exp_config_entries_to_modify", {}) or {}
        relax_delay = exp_entries_to_modify.get("relax_delay")
        if relax_delay is None:
            raise ValueError("You must pass 'relax_delay' in exp_config_entries_to_modify.")
        if not isinstance(relax_delay, (int, float)):
            raise TypeError("'relax_delay' must be a number (microseconds).")
        if relax_delay < 0:
            raise ValueError("'relax_delay' must be >= 0.")


