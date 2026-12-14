"""
AnaRabiPopMeasQTemps.py

This script uses Rabi population tracking to estimate the physical temperature of the qubit. It translates population ratios into kelvin values.

Dependencies:
    - AnaQSpec, AnaRabiPopMeas, AnalysisClass, datetime, numpy

Usage:
    Import the module and use the functions such as AnaRabiPopMeasQTemps, load_all, run_analysis, qtemps_demo, nearest_qspec as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import datetime
import numpy as np

from .AnalysisClass import AnalysisClass
from .AnaQSpec import AnaQSpec
from .AnaRabiPopMeas import AnaRabiPopMeas

## >TODO< This needs a demo function
class AnaRabiPopMeasQTemps(AnalysisClass):
    """
    Orchestrates QSpec + RabiPopMeas to compute effective qubit temperatures (QTemps).

    required_ana_keys:
        - number_of_qubits (int)
        - temp_convert_fn (callable): (A_e, A_g, qubit_freq_MHz) -> (T_K, T_mK, P_e, qfreq_used)
        - temp_error_fn (callable): (A1, A2, Pe, T_mK, qubit_freq_MHz, sigma_A1, sigma_A2, sigma_qfreq_MHz) -> T_err

    optional_ana_keys:
        - plot (bool)            -> forwarded to RPM.run_analysis
        - outerFolder (str|None) -> forwarded to RPM plotting
        - cutoff_timestamp (float, seconds since epoch)
        - figure_quality (int)   -> only for plotting paths you hook up
    """
    expt_name = "power_rabi_ef" #rabi population measurements use this experiment
    datagroup = "RabiPopMeas"
    folder = "study_data"

    required_ana_keys = ["number_of_qubits", "temp_convert_fn", "temp_error_fn"]
    optional_ana_keys = ["plot", "outerFolder", "cutoff_timestamp", "figure_quality"]

    def load_all(self, verbose=False):
        data = {}

        # --- QSPEC ---
        qspec = AnaQSpec(self.data_dir, self.dataset, self.qubit_index, ana_params={"plot_idxs": []})
        qspec_data = qspec.load_all(verbose=verbose)
        qspec_res  = qspec.run_analysis(verbose=verbose)
        qspec.cleanup()
        del qspec

        data["qspec_dates"] = qspec_data["dates"]        # [datetime]
        data["qspec_freqs"] = qspec_res["freqs"]         # [float MHz]
        data["qspec_errs"]  = qspec_res["errs"]          # [float MHz]

        # --- RPM ---
        num_q = int(self.ana_params["number_of_qubits"])
        rpm = AnaRabiPopMeas(self.data_dir, self.dataset, self.qubit_index)
        rpm_data = rpm.load_all(tot_number_of_qubits=num_q, verbose=verbose)  # uses your names
        rpm_res  = rpm.run_analysis(
            verbose=verbose,
            plot=bool(self.ana_params.get("plot", False)),
            outerFolder=self.ana_params.get("outerFolder", None),
        )
        rpm.cleanup(); del rpm

        # Stash both load_all + run_analysis outputs
        data["rpm_load"] = rpm_data
        data["rpm_out"]  = rpm_res

        self.analysis_data = data
        return data

    def run_analysis(self, verbose=False):
        ad = self.analysis_data

        # QSPEC series
        q_dates = ad["qspec_dates"]
        q_freqs = ad["qspec_freqs"]
        q_errs  = ad["qspec_errs"]

        # RPM load_all names (your list)
        rpmL = ad["rpm_load"]
        rpm_dates_all  = rpmL["dates"]                # all rounds (datetime)
        rpm_qfreqs_all = rpmL["qspec_ge_freqs"]       # all rounds (may be filled/None depending on save time)

        # RPM run_analysis names (valid rounds only)
        rpmR = ad["rpm_out"]
        dates_valid = rpmR["dates_valid"]             # [datetime] valid only
        A1          = rpmR["A_amp_Pe"]
        A2          = rpmR["A_amp_Pg"]
        A1_err      = rpmR["A_amp_err_Pe"]
        A2_err      = rpmR["A_amp_err_Pg"]
        skipped     = set(rpmR.get("skipped_rounds", []))

        # Prefer qspec_ge_freqs_valid if provided; else derive by dropping skipped
        if "qspec_ge_freqs_valid" in rpmR and rpmR["qspec_ge_freqs_valid"]:
            rpm_qfreqs_valid = rpmR["qspec_ge_freqs_valid"]
        else:
            # Build valid-index view from load_all arrays
            # valid idx are those not in skipped (indices over full n)
            n_all = rpmL["n"]
            valid_indices = [i for i in range(n_all) if i not in skipped]
            rpm_qfreqs_valid = [rpm_qfreqs_all[i] if i < len(rpm_qfreqs_all) else None for i in valid_indices]

        # Cutoff rule (seconds since epoch)
        cutoff_ts = float(self.ana_params.get(
            "cutoff_timestamp",
            datetime.datetime(2025, 4, 11, 19, 0).timestamp())
        )

        # Build QSpec entries for nearest-neighbor lookup
        qspec_entries = []
        for dt, f, e in zip(q_dates, q_freqs, q_errs):
            try:
                qspec_entries.append({
                    "timestamp": float(dt.timestamp()),
                    "freq_MHz": float(f),
                    "Qfreq_fit_err": float(e) if e is not None else None
                })
            except Exception:
                continue

        def nearest_qspec(ts):
            if not qspec_entries:
                return None
            return min(qspec_entries, key=lambda x: abs(x["timestamp"] - ts))

        temp_convert_fn = self.ana_params["temp_convert_fn"]
        temp_error_fn   = self.ana_params["temp_error_fn"]

        out = {
            "dates": [], "A1": [], "A2": [], "A1_err": [], "A2_err": [],
            "qubit_freq_MHz": [], "Qfreq_fit_err": [],
            "P_e": [], "T_mK": [], "T_mK_err": [],
            "skipped_round_idxs": [], "cutoff_timestamp": cutoff_ts,
        }

        for i, dt in enumerate(dates_valid):
            ts = float(dt.timestamp())
            a1, a2 = A1[i], A2[i]
            a1e, a2e = A1_err[i], A2_err[i]
            rpm_qf = rpm_qfreqs_valid[i] if i < len(rpm_qfreqs_valid) else None

            # Need amplitudes + errors
            if any(x is None for x in (a1, a2, a1e, a2e)):
                if verbose:
                    print(f"[qtemps skip] valid round {i+1}: missing amplitude/error")
                out["skipped_round_idxs"].append(i)
                continue

            # Choose frequency per cutoff rule
            if (ts > cutoff_ts) and (rpm_qf is not None):
                qmatch = nearest_qspec(ts)
                qfreq_used = float(rpm_qf)
                qfreq_err  = qmatch["Qfreq_fit_err"] if qmatch else None
            else:
                qmatch = nearest_qspec(ts)
                if not qmatch:
                    if verbose:
                        print(f"[qtemps skip] valid round {i+1}: no QSpec match")
                    out["skipped_round_idxs"].append(i)
                    continue
                qfreq_used = float(qmatch["freq_MHz"])
                qfreq_err  = qmatch["Qfreq_fit_err"]

            # Convert --> Temp + Pe
            try:
                T_K, T_mK, P_e, qfreq_from_model = temp_convert_fn(a1, a2, qfreq_used)
            except Exception as e:
                if verbose:
                    print(f"[qtemps skip] valid round {i+1}: temp_convert_fn failed: {e}")
                out["skipped_round_idxs"].append(i)
                continue

            # Propagate error
            try:
                T_err = temp_error_fn(
                    A1=a1, A2=a2, Pe=P_e, T_mK=T_mK,
                    qubit_freq_MHz=qfreq_used,
                    sigma_A1=a1e, sigma_A2=a2e,
                    sigma_qfreq_MHz=qfreq_err
                )
            except Exception as e:
                if verbose:
                    print(f"[qtemps skip] valid round {i+1}: temp_error_fn failed: {e}")
                out["skipped_round_idxs"].append(i)
                continue

            # Record
            out["dates"].append(dt)
            out["A1"].append(float(a1)); out["A2"].append(float(a2))
            out["A1_err"].append(float(a1e)); out["A2_err"].append(float(a2e))
            out["qubit_freq_MHz"].append(float(qfreq_used))
            out["Qfreq_fit_err"].append(float(qfreq_err) if qfreq_err is not None else None)
            out["P_e"].append(float(P_e))
            out["T_mK"].append(float(T_mK))
            out["T_mK_err"].append(float(T_err) if T_err is not None else None)

        self.analysis_result = out
        return out

    # convenience
    def qtemps_demo(self, verbose=False):
        self.load_all(verbose=verbose)
        res = self.run_analysis(verbose=verbose)
        return (res["dates"], res["T_mK"], res["T_mK_err"],
                res["P_e"], res["qubit_freq_MHz"], res["Qfreq_fit_err"])
