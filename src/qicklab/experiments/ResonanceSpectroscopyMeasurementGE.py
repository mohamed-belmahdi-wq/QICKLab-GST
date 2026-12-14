"""
ResonanceSpectroscopyMeasurementGE.py

This runs the basic sweeps finding where your readout cavity resonates. It is one of the first calibrations you'll do.

Dependencies:
    - BaseQubitExperiment, analysis, hardware, numpy, tqdm

Usage:
    Import the module and use the functions such as ResonanceSpectroscopyMeasurementGE, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

import numpy as np
from tqdm import tqdm
from ..hardware.programs.SingleToneSpectroscopyGEProgram import SingleToneSpectroscopyGEProgram
from ..analysis.data_tools.h5_data import extract_resonator_frequencies
from ..analysis.plotting.res_plotting import plot_res_spectroscopy
from .BaseQubitExperiment import BaseQubitExperiment
class ResonanceSpectroscopyMeasurementGE(BaseQubitExperiment):
    """
    Resonator spectroscopy with the qubit in the |g> state (no preparation pulse).
    Sweeps the resonator probe frequency to measure the ground-state resonator response,
    computes the amplitude spectrum, and extracts the g-state resonator frequency, which
    can be used for readout in |g>-->|e> qubit measurements. Optionally plots the
    spectroscopy results and highlights the resonance minima.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling ResonanceSpectroscopyMeasurementGE.

    run() returns:
        - res_freqs (dict): extracted g-state resonator frequencies for each qubit index.
        - fpts (np.ndarray): frequencies swept relative to fcenter.
        - fcenter (np.ndarray): central resonator frequencies used for frequency sweeps.
        - amps (np.ndarray): measured signal magnitudes |I+iQ| across the sweep.
        - config (dict): configuration used for this experiment.
    """
    expt_name = "res_spec_ge"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):

        allowed_expt_names = {"res_spec_ge"}

        self.validate_expt_name(allowed_expt_names)

        fpts = self.exp_cfg["start"] + self.exp_cfg["step_size"] * np.arange(self.exp_cfg["steps"])
        fcenter = self.config['res_freq_ge']
        amps = np.zeros((len(fcenter), len(fpts)))

        for index, f in enumerate(tqdm(fpts)):
            self.config["res_freq_ge"] = fcenter + f

            prog = SingleToneSpectroscopyGEProgram(
                self.system_config['soccfg'],
                reps=self.exp_cfg["reps"],
                final_delay=0.5,
                cfg=self.config
            )
            iq_list = prog.acquire(self.system_config['soc'], soft_avgs=self.exp_cfg["rounds"], progress=self.qick_verbose)
            for i in range(len(self.config['res_freq_ge'])):
                amps[i][index] = np.abs(iq_list[i][:, 0] + 1j * iq_list[i][:, 1])

        amps = np.array(amps)

        if self.save_figs:
            res_freqs = plot_res_spectroscopy(
                qubit_index=self.QubitIndex,
                fpts=fpts,
                fcenter=fcenter,
                amps=amps,
                energy_transition = "ge",
                round_num=self.round_num,
                config=self.config,
                outerFolder=self.outerFolder,
                system_config=self.system_config,
                save_figs=self.save_figs,
                fig_quality=100,
                device_title_word="Resonator",
                xlabel="Frequency (MHz)",
                ylabel="Amplitude (a.u.)",
                find_min=True,
                plot_min_line=True,
                include_min_in_title=True,
                return_min=True,
                fig_filename=None
            )
        else:
            res_freqs = extract_resonator_frequencies(
                    fpts,  # dict: keys are qubit indices (0 means qubit 1) and values are (x_data, y_data)
                    process_offset=True,
                    offsets=fcenter  # dict: keys matching those in data, with offset frequency values
            )
        results_dictionary = {"res_freqs": res_freqs, "fpts": fpts, "fcenter": fcenter, "amps": amps}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary




