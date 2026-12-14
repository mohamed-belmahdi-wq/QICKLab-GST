import datetime
import pytz
import os
from system_config import QICK_experiment
import numpy as np
import json
import pathlib
import h5py
from qicklab import AnaQSpec, AnaT1, AnaSSF, AnaAmpRabi, AnaRSpec
from qicklab import get_abs_min
from qicklab import scatter_plot_vs_time_without_fit_errs, scatter_plot_vs_time_with_fit_errs, plot_histogram_with_gaussian, plot_error_vs_value, plot_with_errs_single_plot, plot_cumulative_distribution
from qicklab import process_experiment_config
from qicklab import (prep_resdata_with_aggregator, prep_qspecdata_with_aggregator, prep_amprabi_data_with_aggregator,
                    prep_t1data_with_aggregator, prep_t2rdata_with_aggregator, prep_t2edata_with_aggregator,
                     find_mean_std, update_run_note, plot_decoherence_vs_run, plot_decoherence_vs_qfreq,
                     plot_metrics_vs_eachother, plot_q1_temp_and_t1, box_whisker, plot_three_metrics_by_freq,
                     plot_three_metrics_by_freq_x_break, plot_three_metrics_by_freq_comp_run_x_break,
                     plot_allan_deviation_largest_continuous_sample, plot_welch_spectral_density_largest_continuous_sample)
###################################################### Set These #######################################################
save_figs = False
fit_saved = True
show_legends = False
verbose = True
signal = 'None'
run_number = 4 #starting from first run with qubits. Run 1 = run4a at quiet, run 2 = run5a at quiet, etc
figure_quality = 100 #ramp this up to like 500 for presentation plots
final_figure_quality = 200
QubitIndex = 0 # Used in some qubit-specific analysis functions
list_of_all_qubits = [0, 1, 2, 3, 4, 5]
energy_transition = "g-e"
energy_transition_res = "g-state"
run_name = 'run4/6transmon/folders_with_SSF_data_entire_run4/ssf_data_and_readoutopt'
run_notes = ('Added IR shielding, better cryo terminators, thermalizing with 0dB attenuator ') #please make it brief for the plot

top_folder_dates = ["2024-11-12_10-00-32", "2024-11-13_08-23-41", "2024-11-17_09-40-05", "2024-11-19_01-21-45"]

################################################## Paths for plot-saving #####################################################
metric_vs_time_plots = f"/exp/cosmiq/data/QUIET/QICK_data/run4/6transmon/analysis_plots/round_robin/metrics_vs_time"
os.makedirs(metric_vs_time_plots, exist_ok=True)

hists_cumul_errs = f"/exp/cosmiq/data/QUIET/QICK_data/run4/6transmon/analysis_plots/round_robin/hists_cumul_errs"
os.makedirs(hists_cumul_errs, exist_ok=True)

################################################## Set Flags #####################################################
analysis_flags = {"get_all_data": False, "replot_data": False, "res_vs_time": False, "qspec_vs_time": False, "PiAmp_vs_time": False,
    "t1_vs_time": False, "t2r_vs_time": False, "t2e_vs_time": False, "t1_hist_cumul_err": False, "t2r_hist_cumul_err": False,
                  "t2e_hist_cumul_err": False, "save_key_stats": False, "update_run_notes": False, "plot_run_comparison":False,
                  "plot_metrics_vs_eachother":False, "box_whisker": False, "psd_metrics": False}

optional_flags = {"plot_errs": False}

################################################## Expt config #####################################################
# Get the config from the json file, do a simple processing to reference the VNA values from the config and return that
expt_cfg_unprocessed = json.loads(pathlib.Path('../configs/QUIET/measurement_config.json').read_text())['expt_cfg']
expt_cfg = process_experiment_config(expt_cfg_unprocessed)
tot_num_of_qubits = expt_cfg_unprocessed["tot_num_of_qubits"]
FRIDGE = expt_cfg_unprocessed["FRIDGE"]

################################################## Data paths ##########################################################
data_root     = "/exp/cosmiq/data/QUIET/QICK_data/run7/6transmon/round_robin_benchmark"
substudies    = ["AB_tests_data"]  # the folder that directly holds the run folders
Qs = list(range(tot_num_of_qubits))  # subset of qubits you want to analyze, can change to [0, 2] or [1, 4, 5] etc.

mindataset = min(top_folder_dates)
maxdataset = max(top_folder_dates)

################################################# 01: Get all data #####################################################
if analysis_flags["get_all_data"]:
    date_times_res_spec, res_freqs = prep_resdata_with_aggregator(data_root, substudies, tot_num_of_qubits, Qs, mindataset, maxdataset, verbose)

    date_times_q_spec, q_freqs, qspec_fit_errs = prep_qspecdata_with_aggregator(data_root, substudies, tot_num_of_qubits, Qs, mindataset, maxdataset, verbose)

    date_times_pi_amps, pi_amps = prep_amprabi_data_with_aggregator(data_root, substudies, tot_num_of_qubits, Qs, mindataset, maxdataset, verbose)

    date_times_t1, t1_vals, t1_fit_errs = prep_t1data_with_aggregator(data_root, substudies, tot_num_of_qubits, Qs, mindataset, maxdataset, verbose)

    date_times_t2r, t2r_vals, t2r_fit_errs = prep_t2rdata_with_aggregator(data_root, substudies, tot_num_of_qubits, Qs, mindataset, maxdataset, verbose)

    date_times_t2e, t2e_vals, t2e_fit_errs = prep_t2edata_with_aggregator(data_root, substudies, tot_num_of_qubits, Qs, mindataset, maxdataset, verbose)
else:
    raise RuntimeError("You must set get_all_data = True to process the data you want to analyze.")

######################################## 02: Plot All Individual Data Plots ###########################################
if analysis_flags["replot_data"]:
    date = '2024-11-13_08-23-41'  #only plot all of the data for one date at a time because there is a lot
    unique_folder_path = "" # used when plot_rabis_Qtemps = True
    outerFolder_data = f"/exp/cosmiq/data/QUIET/QICK_data/run4/6transmon/folders_with_SSF_data_entire_run4/ssf_data_and_readoutopt/{date}/study_data"
    outerFolder_save_plots_data = f"/exp/cosmiq/data/QUIET/QICK_data/run4/6transmon/folders_with_SSF_data_entire_run4/ssf_data_and_readoutopt/{date}/documentation/replotted_data/"
    plotter = PlotAllRR(date, figure_quality, save_figs, fit_saved, signal, run_name, run_number, tot_num_of_qubits, outerFolder_data,
                      outerFolder_save_plots_data, unique_folder_path)
    plotter.run(plot_res_spec = False, plot_q_spec = False, plot_rabi = False, rabi_rolling_avg=False, plot_ss = True,
                plot_ss_hist_only=False,ss_plot_title = None, ss_plot_gef = False, plot_t1 = False, plot_t2r = False,
                plot_t2e = False, plot_rabis_Qtemps = False)

############################################ 03: Resonator Freqs vs Time Plots ###########################################
if analysis_flags["res_vs_time"]:
    scatter_plot_vs_time_with_fit_errs(date_times_res_spec, res_freqs, tot_num_of_qubits, f"{energy_transition_res} Resonator Frequency", "res_freqs_ge", metric_vs_time_plots,
                                       "Resonator Frequency (MHz)", show_legends, final_figure_quality)
    # plot_with_errs_single_plot(date_times_res_spec[QubitIndex], res_freqs[QubitIndex], y_data_name="Resonator Frequency", save_name="res_spec_Q1", save_folder_path= metric_vs_time_plots, y_label="Resonator Frequency (MHz)")

########################################## 04: Qubit Freqs vs Time Plots #############################################
if analysis_flags["qspec_vs_time"]:
    qspec_errs = qspec_fit_errs if optional_flags["plot_errs"] else None
    scatter_plot_vs_time_with_fit_errs(date_times_q_spec, q_freqs, tot_num_of_qubits, f"{energy_transition} Qubit Frequency", "qfreqs_ge", metric_vs_time_plots,
                                       "Qubit Frequency (MHz)", show_legends, qspec_errs, final_figure_quality)
    # plot_with_errs_single_plot(date_times_q_spec[QubitIndex], q_freqs[QubitIndex], qspec_errs[QubitIndex], "Qubit Frequency", "qfreqs_ge", metric_vs_time_plots, "Qubit Frequency (MHz)")

############################################### 05: Pi Amp vs Time Plots ###############################################
if analysis_flags["PiAmp_vs_time"]:
    scatter_plot_vs_time_with_fit_errs(date_times_pi_amps, pi_amps, tot_num_of_qubits, f"{energy_transition} Pi Amp", "pi_amps_ge", metric_vs_time_plots,
                                       "Pi Amp Gain (a.u.)", show_legends, final_figure_quality)
    # plot_with_errs_single_plot(date_times_pi_amps[QubitIndex], pi_amps[QubitIndex], y_data_name="Pi Amp", save_name="pi_amps_ge", save_folder_path= metric_vs_time_plots, y_label= "Pi Amp Gain (a.u.)")
################################################ 06: T1 vs Time Plots #################################################
if analysis_flags["t1_vs_time"]:
    t1_errs = t1_fit_errs if optional_flags["plot_errs"] else None
    scatter_plot_vs_time_with_fit_errs(date_times_t1, t1_vals, tot_num_of_qubits, f"{energy_transition} T1", "t1_ge", metric_vs_time_plots,
                                       "T1 (us)", show_legends, t1_errs, final_figure_quality)
    # plot_with_errs_single_plot(date_times_t1[QubitIndex], t1_vals[QubitIndex], t1_errs[QubitIndex], "T1", "t1_ge", metric_vs_time_plots, "T1 (us)")
################################################# 07: T2R vs Time Plots ################################################
if analysis_flags["t2r_vs_time"]:
    t2r_errs = t2r_fit_errs if optional_flags["plot_errs"] else None
    scatter_plot_vs_time_with_fit_errs(date_times_t2r, t2r_vals, tot_num_of_qubits, f"{energy_transition} T2 Ramsey", "t2r_ge", metric_vs_time_plots,
                                       "T2R (us)", show_legends, t2r_errs, final_figure_quality)
    # plot_with_errs_single_plot(date_times_t2r[QubitIndex], t2r_vals[QubitIndex], t2r_errs[QubitIndex], "T2 Ramsey", "t2r_ge", metric_vs_time_plots, "T2R (us)")

################################################# 08: T2E vs Time Plots ################################################
if analysis_flags["t2e_vs_time"]:
    t2e_errs = t2e_fit_errs if optional_flags["plot_errs"] else None
    scatter_plot_vs_time_with_fit_errs(date_times_t2e, t2e_vals, tot_num_of_qubits, f"{energy_transition} T2 Echo", "t2e_ge", metric_vs_time_plots,
                                       "T2E (us)", show_legends, t2e_errs, final_figure_quality)
    # plot_with_errs_single_plot(date_times_t2e[QubitIndex], t2e_vals[QubitIndex], t2e_errs[QubitIndex], "T2 Echo", "t2e_ge", metric_vs_time_plots, "T2E (us)")

############################################## 09: T1 hist/cumul/err Plots #############################################
if analysis_flags["t1_hist_cumul_err"]:
    data_dict_t1 = {qi: t1_vals[qi] for qi in range(tot_num_of_qubits)}
    date_dict_t1 = {qi: [str(date_times_t1[qi][0])] for qi in range(tot_num_of_qubits)}
    error_dict_t1 = {qi: t1_fit_errs[qi] for qi in range(tot_num_of_qubits)}

    t1_gaussian_fit_data, t1_mean_values, t1_std_values = plot_histogram_with_gaussian(data_dict_t1, date_dict_t1, "t1_ge", hists_cumul_errs, f"{energy_transition} T1", "T1 (us)", "Counts", show_legends= show_legends)
    plot_error_vs_value(data_dict_t1, error_dict_t1, "t1_ge", hists_cumul_errs, f"{energy_transition} T1", "T1 (us)", "Fit Error (us)", show_legends)
    plot_cumulative_distribution(data_dict_t1, t1_gaussian_fit_data, "t1_ge", hists_cumul_errs, f"{energy_transition} T1", "T1 (us)", "CDF")

############################################## 10: T2R hist/cumul/err Plots ############################################
if analysis_flags["t2r_hist_cumul_err"]:
    data_dict_t2r = {qi: t2r_vals[qi] for qi in range(tot_num_of_qubits)}
    date_dict_t2r = {qi: [str(date_times_t2r[qi][0])] for qi in range(tot_num_of_qubits)}
    error_dict_t2r = {qi: t2r_fit_errs[qi] for qi in range(tot_num_of_qubits)}

    t2r_gaussian_fit_data, t2r_mean_values, t2r_std_values = plot_histogram_with_gaussian(data_dict_t2r, date_dict_t2r, "t2r_ge", hists_cumul_errs, f"{energy_transition} T2 Ramsey", "T2R (us)", "Counts", show_legends= show_legends)
    plot_error_vs_value(data_dict_t2r, error_dict_t2r, "t2r_ge", hists_cumul_errs, f"{energy_transition} T2 Ramsey", "T2R (us)", "Fit Error (us)", show_legends)
    plot_cumulative_distribution(data_dict_t2r, t2r_gaussian_fit_data, "t2r_ge", hists_cumul_errs, f"{energy_transition} T2 Ramsey", "T2R (us)", "CDF")

############################################## 11: T2E hist/cumul/err Plots ############################################
if analysis_flags["t2e_hist_cumul_err"]:
    data_dict_t2e = {qi: t2e_vals[qi] for qi in range(tot_num_of_qubits)}
    date_dict_t2e = {qi: [str(date_times_t2e[qi][0])] for qi in range(tot_num_of_qubits)}
    error_dict_t2e = {qi: t2e_fit_errs[qi] for qi in range(tot_num_of_qubits)}

    t2e_gaussian_fit_data, t2e_mean_values, t2e_std_values = plot_histogram_with_gaussian(data_dict_t2e, date_dict_t2e, "t2e_ge", hists_cumul_errs, f"{energy_transition} T2 Echo", "T2E (us)", "Counts", show_legends= show_legends)
    plot_error_vs_value(data_dict_t2e, error_dict_t2e, "t2e_ge", hists_cumul_errs, f"{energy_transition} T2 Echo", "T2E Value (us)", "Fit Error (us)", show_legends)
    plot_cumulative_distribution(data_dict_t2e, t2e_gaussian_fit_data, "t2e_ge", hists_cumul_errs, f"{energy_transition} T2 Echo", "T2E (us)", "CDF")

############################# 12: Save the Key Statistics for This Run to Compare Later #################################
#need to run 00,01, and 08-10 before this to get all of the variables
if analysis_flags["save_key_stats"]:
    t1_mean_values, t1_std_values = find_mean_std(t1_vals)
    t2r_mean_values, t2r_std_values = find_mean_std(t2r_vals)
    t2e_mean_values, t2e_std_values = find_mean_std(t2e_vals)

    saver = SaveRunData(ana_params = {"run_number": run_number, "run_notes": run_notes})
    saver.run(date_times_res_spec, date_times_q_spec, date_times_pi_amps, date_times_t1, date_times_t2r, date_times_t2e,
              res_freqs, q_freqs, pi_amps, t1_vals, t1_fit_errs, t1_std_values, t1_mean_values, t2r_vals, t2r_fit_errs,
              t2r_mean_values, t2r_std_values, t2e_vals, t2e_fit_errs, t2e_mean_values, t2e_std_values)

################################## 13: Update Saved Run Notes For Comparison Plot ######################################
if analysis_flags["update_run_notes"]:
    run_number_to_update = 2
    new_run_notes = ("Added more eccosorb filters and a lpf on mxc before and after the device. Added thermometry "
                     "next to the device")
    updater = update_run_note(fridge, run_number_to_update, new_run_notes)

############################################### 14: Run Comparison Plots ##############################################
if analysis_flags["plot_run_comparison"]:
    run_number_list = [1,2]
    plot_decoherence_vs_run(run_number_list, skip_qubit_t2e=False, qubit_to_skip_t2e=0)

    #compare median qubit freq to median decoherence by run number
    plot_decoherence_vs_qfreq(run_number_list)

<<<<<<< HEAD
# ########################################## 16: Metrics Vs Temperature Plots ############################################
=======
# t1_vals_r2 = loaded_data['t1_vals']
# t2r_vals_r2 = loaded_data['t2r_vals']
# t2e_vals_r2 = loaded_data['t2e_vals']
# comparing_runs.plot_freqs_vs_run()
# comparing_runs.plot_decoherence_vs_run(skip_qubit_t2e=False, qubit_to_skip_t2e=0)
# #compare median qubit freq to median decoherence by run number
# comparing_runs.plot_decoherence_vs_qfreq()
#
# ########################################## 16: Metrics Vs Fridge Temperature Plots ############################################
>>>>>>> origin/development
# therm = GetThermData(f'/data/QICK_data/{run_name}/Thermometer_Data/')
# #mcp2_dates are just the dates over which thermometry data was taken, works for both datasets
# mcp2_dates, mcp2_temps, magcan_temps = therm.run()
#
# res_spec_vs_temp = ResonatorFreqVsTemp(figure_quality, final_figure_quality, tot_num_of_qubits, top_folder_dates,
#                                        save_figs, fit_saved, signal, run_name)
# date_times, res_freqs = res_spec_vs_temp.run()
# res_spec_vs_temp.plot(date_times, res_freqs, mcp2_dates, magcan_temps, show_legends)
#
# q_spec_vs_temp = QubitFreqsVsTemp(figure_quality, final_figure_quality, tot_num_of_qubits, top_folder_dates,
#                                   save_figs, fit_saved, signal, run_name)
# date_times, q_freqs = q_spec_vs_temp.run()
# q_spec_vs_temp.plot(date_times, q_freqs, mcp2_dates, mcp2_temps, show_legends)
#
# pi_amps_vs_temp = PiAmpsVsTemp(figure_quality, final_figure_quality, tot_num_of_qubits, top_folder_dates, save_figs,
#                                fit_saved,signal, run_name)
# date_times, pi_amps = pi_amps_vs_temp.run()
#
# pi_amps_vs_temp.plot(date_times, pi_amps, mcp2_dates, mcp2_temps, show_legends)
#
# t1_vs_temp = T1VsTemp(figure_quality, final_figure_quality, tot_num_of_qubits, top_folder_dates, save_figs, fit_saved,
#                  signal, run_name)
# date_times, t1_vals = t1_vs_temp.run()
# t1_vs_temp.plot(date_times, t1_vals, mcp2_dates, mcp2_temps, show_legends)
#
# t2r_vs_temp = T2rVsTemp(figure_quality, final_figure_quality, tot_num_of_qubits, top_folder_dates, save_figs, fit_saved,
#                  signal, run_name)
# date_times, t2r_vals = t2r_vs_temp.run()
# t2r_vs_temp.plot(date_times, t2r_vals, mcp2_dates, mcp2_temps, show_legends)
#
# t2e_vs_temp = T2eVsTemp(figure_quality, final_figure_quality, tot_num_of_qubits, top_folder_dates, save_figs, fit_saved,
#                  signal, run_name)
# date_times, t2e_vals = t2e_vs_temp.run()
# t2e_vs_temp.plot(date_times, t2e_vals, mcp2_dates, mcp2_temps, show_legends)
#
########################################## 16: Metrics Vs Each Other ############################################
if analysis_flags["plot_metrics_vs_eachother"]:
    plot_metrics_vs_eachother(fridge, run_name, number_of_qubits, final_figure_quality,date_times_q_spec, q_freqs, date_times_t1, t1_vals, metric_1_label = 'Q Freq (MHz)',
                 metric_2_label = 'T1 (us)')
    plot_metrics_vs_eachother(fridge, run_name, number_of_qubits, final_figure_quality,date_times_pi_amps, pi_amps, date_times_t1, t1_vals, metric_1_label = 'Pi Amp (a.u.)',
                 metric_2_label = 'T1 (us)')

    plot_metrics_vs_eachother(fridge, run_name, number_of_qubits, final_figure_quality,date_times_q_spec, q_freqs, date_times_t2r, t2r_vals, metric_1_label = 'Q Freq (MHz)',
                 metric_2_label = 'T2R (us)')
    plot_metrics_vs_eachother(fridge, run_name, number_of_qubits, final_figure_quality,date_times_pi_amps, pi_amps, date_times_t2r, t2r_vals, metric_1_label = 'Pi Amp (a.u.)',
                 metric_2_label = 'T2R (us)')

    plot_metrics_vs_eachother(fridge, run_name, number_of_qubits, final_figure_quality,date_times_q_spec, q_freqs, date_times_t2e, t2e_vals, metric_1_label = 'Q Freq (MHz)',
                 metric_2_label = 'T2E (us)')
    plot_metrics_vs_eachother(fridge, run_name, number_of_qubits, final_figure_quality,date_times_pi_amps, pi_amps, date_times_t2e, t2e_vals, metric_1_label = 'Pi Amp (a.u.)',
                 metric_2_label = 'T2E (us)')

    plot_metrics_vs_eachother(fridge, run_name, number_of_qubits, final_figure_quality,date_times_q_spec, q_freqs, date_times_pi_amps, pi_amps, metric_1_label = 'Q Freq (MHz)',
                 metric_2_label = 'Pi Amp (a.u.)')

    #Q1 temperatures and other metrics vs time, for 1 qubit
    plot_q1_temp_and_t1(run_name, final_figure_quality, q1_temps=q1_temps, q1_t1_times=qubit1_times, q1_temp_times=q1_temp_times,
                                q1_t1_vals=qubit1_t1, temp_label="Qubit Temp (mK)", t1_label="T1 (us)",
                                magcan_dates = mcp2_dates, magcan_temps = magcan_temps, magcan_label = "Mag Can Temp (mK)",
                                mcp2_dates = mcp2_dates, mcp2_temps = mcp2_temps, mcp2_label = "MCP2 Temp (mK)",
                                Q1_freqs = Q1_freqs, Q1_dates_spec = Q1_dates_spec, qspec_label = "Q1 Frequency (MHz)",
                                date_times_pi_amps_Q1 = date_times_pi_amps_Q1, pi_amps_Q1 = pi_amps_Q1,
                                pi_amps_label = "Pi Amp (a.u.)")

# ##################################### 17: Box And Whisker Qubit Comparison ############################################
if analysis_flags["box_whisker"]:
    boxwhisker = PlotBoxWhisker(run_name, tot_num_of_qubits, final_figure_quality)
    boxwhisker.plot(run_name, number_of_qubits, final_figure_quality, res_freqs, metric_label="Resonator Frequencies (MHz)")
    boxwhisker.plot(run_name, number_of_qubits, final_figure_quality, q_freqs, metric_label="Qubit Frequencies (MHz)")
    boxwhisker.plot(run_name, number_of_qubits, final_figure_quality, pi_amps, metric_label="Pi Amplitude (a.u.)")
    boxwhisker.plot(run_name, number_of_qubits, final_figure_quality, t1_vals, metric_label="T1 (us)")
    boxwhisker.plot(run_name, number_of_qubits, final_figure_quality, t2r_vals, metric_label="T2R (us)")
    boxwhisker.plot(run_name, number_of_qubits, final_figure_quality, t2e_vals, metric_label="T2E (us)")
    boxwhisker.plot_three_metrics(run_name, number_of_qubits, final_figure_quality, t1_vals, t2r_vals, t2e_vals)

    q_freq_means, q_freq_std = find_mean_std(q_freqs)
    boxwhisker.plot_three_metrics_by_freq(run_name, number_of_qubits, final_figure_quality, q_freq_means, t1_vals, t2r_vals, t2e_vals)
    boxwhisker.plot_three_metrics_by_freq_x_break(run_name, number_of_qubits, final_figure_quality, q_freq_means, t1_vals, t2r_vals, t2e_vals)
    boxwhisker.plot_three_metrics_by_freq_comp_run_x_break(run_name, number_of_qubits, final_figure_quality, q_freq_means, t1_vals, t2r_vals, t2e_vals,t1_vals_r2, t2r_vals_r2, t2e_vals_r2, plot_outliers=False)

# ################################## 18: Allan Deviation/ Welch Spectral Density #########################################
if analysis_flags["psd_metrics"]:
    plot_allan_deviation_largest_continuous_sample(date_times_q_spec, q_freqs, number_of_qubits, show_legends=show_legends, label='QFreq')
    plot_allan_deviation_largest_continuous_sample(date_times_t1, t1_vals, number_of_qubits, show_legends=show_legends, label='T1')
    plot_allan_deviation_largest_continuous_sample(date_times_t2r, t2r_vals, number_of_qubits, show_legends=show_legends, label='T2R')
    plot_allan_deviation_largest_continuous_sample(date_times_t2e, t2e_vals, number_of_qubits, show_legends=show_legends, label='T2E')

    plot_welch_spectral_density_largest_continuous_sample(date_times_q_spec, q_freqs, number_of_qubits, show_legends=show_legends, label='QFreq')
    plot_welch_spectral_density_largest_continuous_sample(date_times_t1, t1_vals, number_of_qubits, show_legends=show_legends, label='T1')
    plot_welch_spectral_density_largest_continuous_sample(date_times_t2r, t2r_vals, number_of_qubits, show_legends=show_legends, label='T2R')
    plot_welch_spectral_density_largest_continuous_sample(date_times_t2e, t2e_vals, number_of_qubits, show_legends=show_legends, label='T2E')

# ################################################### 19: Extra #########################################################
# plotter = PlotMetricDependencies(run_name, tot_num_of_qubits, final_figure_quality, FRIDGE)
# plotter.plot_shared_datetimes(date_times_q_spec, q_freqs, qspec_fit_errs, metric_1_label = 'Q Freq (MHz)',
#              metric_2_label = 'Q Freq Fit Err (MHz)')
# plotter.scatter_plot_two_y_axis(date_times_q_spec, q_freqs, date_times_q_spec, qspec_fit_errs, metric_1_label = 'Q Freq (MHz)',
#              metric_2_label = 'Q Freq Fit Err (MHz)')

# plot SSF historgrams nicely
#
# outerFolder = '/data/QICK_data/run6/6transmon/Round_Robin_Benchmark/Data/2025-03-15/'
# outerFolder_save_plots = f"/data/QICK_data/{run_name}/Round_Robin_Benchmark/Data/run3_ss_hist_plots/"
# plotter = PlotAllRR('2025-03-15', figure_quality, save_figs, fit_saved, signal, run_name, tot_num_of_qubits, outerFolder,
#                   outerFolder_save_plots)
# plotter.run(plot_res_spec = False, plot_q_spec = False, plot_rabi = False, plot_ss = True, plot_ss_hist_only=True,
#             ss_plot_title='Run 3', plot_t1 = False,
#             plot_t2r = False, plot_t2e = False)
# outerFolder = '/home/quietuser/Downloads/2024-12-17-20250316T015414Z-001/2024-12-17/'
# outerFolder_save_plots = f"/data/QICK_data/{run_name}/Round_Robin_Benchmark/Data/run2_ss_hist_plots/"
# plotter = PlotAllRR('2024-12-17', figure_quality, save_figs, fit_saved, signal, run_name, tot_num_of_qubits, outerFolder,
#                   outerFolder_save_plots)
# plotter.run(plot_res_spec = False, plot_q_spec = False, plot_rabi = False, plot_ss = True, plot_ss_hist_only=True,
#             ss_plot_title='Run 2', plot_t1 = False,
#             plot_t2r = False, plot_t2e = False)