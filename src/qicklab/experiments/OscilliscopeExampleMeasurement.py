"""
OscilliscopeExampleMeasurement.py

This diagnostic loop sends pulses to the board. Use it to look at raw traces on your lab scope.

Dependencies:
    - BaseQubitExperiment, hardware

Usage:
    Import the module and use the functions such as OscilliscopeExampleMeasurement, run as needed.

Theme of this file:
This file implements high-level experimental loops. If you want to do low-level pulse parameter tuning, please go to the src/qicklab/hardware/programs folder. If you need deep curve-fitting logic, please go to src/qicklab/analysis/fit_tools.
"""

from ..hardware.programs.OscilliscopeExampleProgram import OscilliscopeExampleProgram
from .BaseQubitExperiment import BaseQubitExperiment
class OscilliscopeExampleMeasurement(BaseQubitExperiment):
    """
    Example measurement using an oscilloscope-style acquisition. Runs a simple program,
    records decimated I/Q time traces for the selected qubit, and returns them with
    the corresponding time axis.

    This class inherits its parameters from BaseQubitExperiment, where they are initialized;
    defaults are set there, and any parameters you wish to change must be passed explicitly
    when calling OscilliscopeExampleMeasurement.

    run() returns:
        - I, Q (np.ndarray): in-phase and quadrature time-domain signals.
        - t (np.ndarray): time axis corresponding to the I/Q samples.
    """
    expt_name = "length_rabi_ge"
    required_exp_keys = []
    optional_exp_keys = []

    def run(self):
        allowed_expt_names = {"length_rabi_ge"}

        self.validate_expt_name(allowed_expt_names)

        prog = OscilliscopeExampleProgram(self.system_config['soccfg'], reps=1, final_delay=0.1, cfg=self.config)
        iq_list = prog.acquire_decimated(self.system_config['soc'], soft_avgs=self.config['soft_avgs'])

        I = iq_list[self.QubitIndex][:, 0]
        Q = iq_list[self.QubitIndex][:, 1]

        t = prog.get_time_axis(ro_index=0)
        # plt.figure()
        # plt.plot(t, I, label="I value")
        # plt.plot(t, Q, label="Q value")
        # plt.plot(t, np.abs(iq_list[0].dot([1, 1j])), label="magnitude")
        # plt.legend()
        # plt.ylabel("a.u.")
        # plt.xlabel("us")
        # plt.show()
        results_dictionary = {"I": I, "Q": Q, "t": t}
        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary
