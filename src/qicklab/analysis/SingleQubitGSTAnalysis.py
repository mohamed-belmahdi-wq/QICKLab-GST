"""Calibrate the readout, classify GST shots, and run pyGSTi analysis."""

import numpy as np
import pygsti

from qicklab.analysis.plotting.ssf_plotting import hist_ssf
from qicklab.analysis.analysis_tools.shot_tools import rotate_and_threshold


class SingleQubitGSTAnalysis:

    def __init__(self, QubitIndex=0):
        self.QubitIndex = QubitIndex

    def calibrate_and_classify(
        self,
        ssf_references,
        config,
        gst_results,
        save_dir
    ):
        """
        Determine the single-shot discriminator from the acquired reference
        measurements and analyze all GST measurement results.
        """
        I_g, Q_g, I_e, Q_e = ssf_references

        fid, threshold, theta, ig_new, ie_new = hist_ssf(
            QubitIndex=self.QubitIndex,
            round_num=0,
            outerFolder=str(save_dir),
            data=[I_g, Q_g, I_e, Q_e],
            cfg=config,
            plot=True
        )
        classified_results = self.analyze_gst_results(
            gst_results=gst_results["results"], threshold=threshold, theta=theta
        )
        ssf = {
            "fidelity": fid, "threshold": threshold, "theta": theta,
            "ig_new": ig_new, "ie_new": ie_new,
            "I_g": I_g, "Q_g": Q_g, "I_e": I_e, "Q_e": Q_e,
        }
        return {"ssf": ssf, "gst": classified_results}

    def analyze_gst_results(self, gst_results, threshold, theta):
        """
        Apply the single-shot discriminator to the I/Q results from each
        GST sequence and calculate the outcome counts.
        """
        analyzed_results = []

        for result in gst_results:
            I = result["I"]
            Q = result["Q"]

            # Use existing rotation and threshold method.
            I_rotated, Q_rotated, states = rotate_and_threshold(I, Q, theta, threshold)

            counts = {"0": int(np.sum(states == 0)), "1": int(np.sum(states == 1))}
            analyzed_result = dict(result)
            analyzed_result["I_rotated"] = I_rotated
            analyzed_result["Q_rotated"] = Q_rotated
            analyzed_result["states"] = states
            analyzed_result["counts"] = counts
            analyzed_results.append(analyzed_result)
        return analyzed_results

    def run_pygsti_analysis(
        self,
        gst_design,
        analyzed_results,
        gst_modes
    ):
        """
        Build a pyGSTi DataSet from the measured GST counts and run
        the pyGSTi GST analysis.
        """
        dataset = pygsti.data.DataSet(outcome_labels=['0', '1'])
        for result in analyzed_results:
            dataset.add_count_dict(result['circuit'], result['counts'])
        dataset.done_adding_data()
        protocol_data = pygsti.protocols.ProtocolData(gst_design, dataset)
        protocol = pygsti.protocols.StandardGST(
            modes=gst_modes
        )
        pygsti_results = protocol.run(protocol_data)
        return pygsti_results
