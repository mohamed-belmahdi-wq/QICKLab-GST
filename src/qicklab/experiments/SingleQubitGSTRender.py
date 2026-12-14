"""
SingleQubitGSTRender.py

Render time-resolved I/Q signals for single-qubit GST circuits on Quiet.
"""

import numpy as np
import matplotlib.pyplot as plt

from pygsti.modelpacks import smq1Q_XYI

from .BaseQubitExperiment import BaseQubitExperiment
from ..hardware.programs.SingleQubitGSTProgram import SingleQubitGSTProgram


class SingleQubitGSTRender(BaseQubitExperiment):

    expt_name = "Readout_Optimization"

    def run(
        self,
        idle_delay,
        shots,
        max_max_length,
        fpr,
        lite,
        germs
    ):


        if germs is None:
            germs = smq1Q_XYI.germs(qubit_labels=(0,), lite=lite)

        gst_design = smq1Q_XYI.create_gst_experiment_design(
            max_max_length=max_max_length,
            qubit_labels=(0,),
            fpr=fpr,
            lite=lite,
            germs=germs
        )

        circuits = list(gst_design.all_circuits_needing_data)

        print("\npyGSTi GST Render")
        print("Number of circuits:", len(circuits))

        results_dictionary = {"circuits": [], "I": [], "Q": [], "t": []}

        for circuit_index, circuit in enumerate(circuits):

            print(
                f"\nRendering circuit {circuit_index + 1}/{len(circuits)}:",
                circuit
            )

            program_cfg = dict(self.config)
            program_cfg["sequence"] = circuit
            program_cfg["idle_delay"] = idle_delay

            gst = SingleQubitGSTProgram(
                self.system_config["soccfg"],
                reps=1,
                final_delay=self.config["relax_delay"],
                cfg=program_cfg
            )

            iq_list = gst.acquire_decimated(
                self.system_config["soc"],
                soft_avgs=shots
            )

            I = iq_list[self.QubitIndex][:, 0]
            Q = iq_list[self.QubitIndex][:, 1]

            t = gst.get_time_axis(ro_index=0)

            plt.figure()
            plt.plot(t, I, label="I value")
            plt.plot(t, Q, label="Q value")
            plt.plot(t, np.abs(iq_list[self.QubitIndex].dot([1, 1j])), label="magnitude")
            plt.legend()
            plt.ylabel("a.u.")
            plt.xlabel("us")
            plt.title(f"GST Circuit: {circuit}")
            plt.show()

            results_dictionary["circuits"].append(str(circuit))
            results_dictionary["I"].append(I)
            results_dictionary["Q"].append(Q)
            results_dictionary["t"].append(t)

        config_dictionary = {"config": self.config}
        return results_dictionary, config_dictionary
