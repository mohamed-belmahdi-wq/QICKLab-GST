"""
SingleQubitGSTMeasurement.py

Low-level GST measurement routine for Quiet.

Purpose:
Generate the GST experiment design using pyGSTi, execute each
GST circuit on Quiet, and collect the individual I/Q measurements.

Experiment:
Standard single-qubit Gate Set Tomography using smq1Q_XYI.

Dependencies:
numpy
pygsti
qick
SingleQubitGSTProgram.py

Usage:
Imported by RunSingleQubitGST.py.

Theme of this file:
GST circuit generation, execution, and I/Q data collection only.
"""

from pygsti.modelpacks import smq1Q_XYI

from ..hardware.programs.SingleQubitGSTProgram import SingleQubitGSTProgram
from ..hardware.programs.SingleShotProgramG import SingleShotProgramG
from ..hardware.programs.SingleShotProgramE import SingleShotProgramE
from .BaseQubitExperiment import BaseQubitExperiment


class SingleQubitGSTMeasurement(BaseQubitExperiment):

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



        # Use default germs if no custom germs are provided.
        if germs is None:
            germs = smq1Q_XYI.germs(qubit_labels=(0,), lite=lite)

        # Generate the GST circuits using pyGSTi.
        gst_design = smq1Q_XYI.create_gst_experiment_design(
            max_max_length=max_max_length,
            qubit_labels=(0,),
            fpr=fpr,
            lite=lite,
            germs=germs
        )

        circuits = list(
            gst_design.all_circuits_needing_data
        )

        print("\npyGSTi GST Experiment")
        print("Number of circuits:", len(circuits))

        results = []

        # Execute each GST circuit.
        for circuit_index, circuit in enumerate(circuits):

            print(
                f"\nCircuit {circuit_index + 1}/{len(circuits)}:",
                circuit
            )

            # Compile once for this distinct circuit.
            program_cfg = dict(self.config)
            program_cfg["sequence"] = circuit
            program_cfg["idle_delay"] = idle_delay
            program_cfg["gst_shots"] = int(shots)

            gst = SingleQubitGSTProgram(
                self.system_config["soccfg"],
                reps=1,
                final_delay=self.config["relax_delay"],
                cfg=program_cfg
            )

            iq_list = gst.acquire(
                self.system_config["soc"],
                soft_avgs=1,
                progress=False
            )

            # one readout window, shots, two quadratures (I and Q).
            I = iq_list[self.QubitIndex][0].T[0]
            Q = iq_list[self.QubitIndex][0].T[1]

            results.append({
                "circuit": circuit,
                "I": I,
                "Q": Q,
            })

        # Return the GST design and all experimental measurements.
        return {
            "design": gst_design,
            "results": results
        }

    def acquire_ssf_references(self):
        """Acquire the ground and excited SSF reference I/Q."""
        ssp_g = SingleShotProgramG(
            self.system_config["soccfg"],
            reps=1,
            final_delay=self.config["relax_delay"],
            cfg=self.config
        )

        iq_list_g = ssp_g.acquire(
            self.system_config["soc"],
            soft_avgs=1,
            progress=False
        )

        I_g = iq_list_g[self.QubitIndex][0].T[0]
        Q_g = iq_list_g[self.QubitIndex][0].T[1]

        ssp_e = SingleShotProgramE(
            self.system_config["soccfg"],
            reps=1,
            final_delay=self.config["relax_delay"],
            cfg=self.config
        )

        iq_list_e = ssp_e.acquire(
            self.system_config["soc"],
            soft_avgs=1,
            progress=False
        )

        I_e = iq_list_e[self.QubitIndex][0].T[0]
        Q_e = iq_list_e[self.QubitIndex][0].T[1]

        return I_g, Q_g, I_e, Q_e
