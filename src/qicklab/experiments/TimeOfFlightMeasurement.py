"""
TimeOfFlightMeasurement.py

This provides a sanity check acting strictly to measure and define exactly how delayed your fridge cables are.

Dependencies:
    - BaseQubitExperiment, analysis, hardware

Usage:
    Import the module and use the functions such as TimeOfFlightMeasurement, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..analysis.plotting.time_of_flight_plotting import plot_time_of_flight
from ..hardware import TimeOfFlightProgram
from .BaseQubitExperiment import BaseQubitExperiment
class TimeOfFlightMeasurement(BaseQubitExperiment):
    """
    Time-of-flight measurement which serves as a quick diagnostic where you ping the resonator at
    its own frequency and look at the signal that comes back through the readout chain. Optionally saves plots.
    By recording the response in time, you can see how the pulse shape appears at the ADC, whether it is delayed,
    distorted, or attenuated compared to expectation.

    This class inherits its parameters from BaseQubitExperiment, where they are
    initialized; defaults are set there, and any parameters you wish to change must
    be passed explicitly when calling TimeOfFlightMeasurement.

    run() returns:
        - average_y_mag_values_last (list[float] or None when save_figs = False): average magnitude over the last 15
          samples of each channel.
        - average_y_mag_values_mid  (list[float] or None when save_figs = False): average magnitude at the middle three
          samples of each channel.
        - average_y_mag_values_oct  (list[float] or None when save_figs = False): average magnitude at the one-eighth
          point (+/-1 sample) of each channel.
        - DAC_attenuator1, DAC_attenuator2 (float or None when save_figs = False): DAC attenuator settings pulled from
          system_config.
        - ADC_attenuator (float or None when save_figs = False): ADC attenuator setting pulled from system_config.
    """
    expt_name = "tof"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"tof"}

        self.validate_expt_name(allowed_expt_names)

        prog = TimeOfFlightProgram(self.system_config['soccfg'], reps=1, final_delay=0.5, cfg=self.config)
        iq_list = prog.acquire_decimated(self.system_config['soc'], soft_avgs=self.config['soft_avgs'])
        if self.save_figs:
            average_y_mag_values_last, average_y_mag_values_mid, average_y_mag_values_oct, DAC_attenuator1, DAC_attenuator2, ADC_attenuator = plot_time_of_flight(self.QubitIndex,prog, self.system_config, iq_list, self.config)
        else:
            average_y_mag_values_last, average_y_mag_values_mid, average_y_mag_values_oct, DAC_attenuator1, DAC_attenuator2, ADC_attenuator = None, None, None, None, None, None,

        results_dictionary = {
            "average_y_mag_values_last": average_y_mag_values_last,
            "average_y_mag_values_mid": average_y_mag_values_mid,
            "average_y_mag_values_oct": average_y_mag_values_oct,
            "DAC_attenuator1": DAC_attenuator1,
            "DAC_attenuator2": DAC_attenuator2,
            "ADC_attenuator": ADC_attenuator
        }
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary
