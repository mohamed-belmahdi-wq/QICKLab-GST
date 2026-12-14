import sys
import numpy as np
np.set_printoptions(threshold=int(1e15)) #need this so it saves absolutely everything returned from the classes
import os
#sys.path.append(os.path.abspath("/home/quietuser/Documents/GitHub/tprocv2_demos/qick_tprocv2_experiments_mux/"))

from analysis_021_plot_allRR_noqick import QubitSpectroscopy
from qicklab.analysis.AnaQSpec import AnaQSpec
from qicklab.analysis.AnaSSF import AnaSSF
from Arianna_non_prebuilt_SSF_doublegauss_funcs import non_prebuilt_ssf_analysis_class
from section_008_save_data_to_h5 import Data_H5
from analysis_014_temp_calcsandplots_cosmiqgpvm import SSFTempCalcAndPlots, combined_Qtemp_studies, RPMTempCalcAndPlots
import glob
import re
import datetime
import json
import pathlib
import ast
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import math
import h5py
from expt_config import expt_cfg, tot_num_of_qubits, FRIDGE
from analysis_021_plot_allRR_noqick import PlotRR_noQick
from qicklab import prep_rpm_qtemps_with_aggregator, process_experiment_config, extract_substudies, qtemps_rpm_pe_times_helper
from qicklab import scatter_plot_vs_time_with_fit_errs, plot_qubit_temp_and_pe_vs_time_RPMs, plot_qubit_temp_pe_freq_vs_time_RPMs, plot_qubit_temperatures_vs_time_RPMs
from qicklab import prep_rpmdata_with_aggregator, process_ssf_and_qfreq_data_qtemps, run_ssf_qtemps, plot_qubit_temperatures_vs_time_ssf, plot_all_qubits_hist_ssf, plot_qubit_temperature_histograms_RPMs
from qicklab import plot_ssf_ge_thresh, plot_gaussians_ssf_qtemps, plot_threshold_split_geSSF, Qtemps_vs_time_comb_methods, Qtemps_vs_time_comb_2subplts, Pe_vs_time_comb_2subplts, Pe_vs_time_comb_methods

#------------------------------------------------------------------------------------------------------------------------------------------------------------------
run_num = 7 # first run with qubits was QUIET run 3, second run with qubits was QUIET run 4, and so forth
run_name = f'run{run_num}/6transmon'
signal = 'None' # Do not change

plot_ssf_gef = False # Do you want to re-plot g-e-f SSF data and save the plots?
replot_RPMs = False # Do you want to re-plot rabi population measurements from RR data?
save_figsRR = False # Do you want to save (or not save) re-plotted RR measurements plots?
save_figs = False # To be used in general for any function or class to saver (or not save) plots.
fit_saved = False # Not used here, set to false.
exclude_temp_sweeps = True # Do you want to exclude the folders that contain data taken during the heater temperature sweep?
verbose = False
get_qtemp_data = False # Do you want to calculate RPM qubit temperatures? This returns RPM qubit temperatures and qubit freqs for specified dates.
get_london_data = True # This returns RPM qubit temperatures, resonator freqs, and qubit freqs for specified dates. Designed for London Penetration analysis.

pre_sciencerun6_data = True # Do you also want to incorporate the run 6 pre-science run data? THis only applies when run_num = 6

figure_quality = 200
theta = 0
threshold = 0

# What method or methods do you want to use to calculate qubit temperatures?
qtemp_method_flags = {"Qtemps_viaRPM": False, "Qtemps_viaSSF_ge_thresh": False, "Qtemps_viaSSF_gmeans_thresh": True, "Qtemps_viaSSF_with_fallback": False,
                      "combined_studies_qtemps": False}

# What analysis plots do you want to make?
analysis_flags = {"Qtemps_vs_time_viaSSF": False,  "Qtemps_vs_time_viaRPM": False, "Threshold_Check_Qtemps_viaSSF": False, "ge_thresh_check_ssf": False,
                  "Qtemps_hists_viaRPM": False, "Qtemps_hists_viaSSF": True, "Pe_vs_time_viaRPM": False, "qtemps_Pe_vs_time_viaRPM": False, "qtemps_Pe_gefreq_vs_time_viaRPM": False,
                  "replot_RPMs": False}

# For combined analysis
comb_analysis_flags = {"Qtemps_vs_time_comb_separate_plts": False,"Qtemps_vs_time_comb_single_plt": False, "Pe_vs_time_comb_separate_plts": False,
                       "Pe_vs_time_comb_single_plt": False }

# For London Penetration Depth analysis
london_flags = {"get_qfreqs_resfreqs_qtemps": False}

# For double-gaussian SSF analysis using non-pre-built functions (ft Dan)
non_prebuilt_ana_flags = {"Qtemps_chi2_hists_viaSSF": True}

################################################## Expt config #####################################################
# Get the config from the json file, do a simple processing to reference the VNA values from the config and return that
expt_cfg_unprocessed = json.loads(pathlib.Path('../configs/QUIET/measurement_config.json').read_text())['expt_cfg']
expt_cfg = process_experiment_config(expt_cfg_unprocessed)
tot_num_of_qubits = expt_cfg_unprocessed["tot_num_of_qubits"]

############################################################################## RPM Set up #######################################################################################################################
#----------------------------------------------------- For qubit temperature calculations via rabi population measurements --------------------------------------------------------------------------------------
# Go to the section of the run you want to analyze.
# Specify which dates you want to loop through. It will process all the files inside all the folders that contain these dates in their title.
# ----------------------------------------------------------------------------- Run 6 --------------------------------------------------------
target_dates_qtemps_RPM_sciencerun = [
    "2025-04-16",
    "2025-04-17",
    "2025-04-18",
    "2025-04-19",
    "2025-04-20",
    "2025-04-21", #starts source on (Co)
    "2025-04-22",
    "2025-04-23", #switched source (to Cs)
    "2025-04-24",
    "2025-04-25",
    "2025-04-26",
    "2025-04-27",
    "2025-04-28", #Cs source moved closer
    "2025-04-29",
    "2025-04-30",
    "2025-05-01",
    "2025-05-02",
    "2025-05-03",
    "2025-05-04", # Cs source removed. No sources in Cleanroom.
    "2025-05-05",
    "2025-05-06",
    "2025-05-07",
    "2025-05-08",
    "2025-05-09",
    "2025-05-10",
    "2025-05-11",
    "2025-05-12",
    "2025-05-13",
    "2025-05-14",
    "2025-05-15",
    "2025-05-16",
    "2025-05-20",
    "2025-05-21",
    "2025-05-28",
    "2025-05-29",
    "2025-05-31",
    "2025-06-01" # Last Science run data
    ]

# For data before heater temperature steps, run 6
# target_dates_qtemps_RPM_sciencerun = [
#     "2025-04-16",
#     "2025-04-17",
#     "2025-04-18",
#     "2025-04-19",
#     "2025-04-20",
#     "2025-04-21", #starts source on (Co)
#     "2025-04-22",
#     "2025-04-23", #switched source (to Cs)
#     "2025-04-24",
#     "2025-04-25",
#     "2025-04-26",
#     "2025-04-27",
#     "2025-04-28", #Cs source moved closer
#     "2025-04-29",
#     "2025-04-30",
#     "2025-05-01",
#     "2025-05-02",
#     "2025-05-03",
#     "2025-05-04", # Cs source removed. No sources in Cleanroom.
#     "2025-05-05",
#     "2025-05-06"]

# For data during Heater temperature steps, run 6 (20mK to 160mK)
# target_dates_qtemps_RPM_sciencerun = ["2025-05-08", "2025-05-09", "2025-05-10", "2025-05-11", "2025-05-12", "2025-05-13", "2025-05-14"]

# For pre-science-run data
target_dates_qtemps_RPM_presciencerun = ['2025-04-11', '2025-04-12']

# Base path of where the data is stored up to the Study Name (TLS_Comprehensive_Study or ef_studies_pre_science_run)
base_dir_sciencerun6_rpm = "/exp/cosmiq/data/QUIET/QICK_data/run6/6transmon/TLS_Comprehensive_Study" # for QUIET run 6 science run data
base_dir_pre_sciencerun6_rpm = "/exp/cosmiq/data/QUIET/QICK_data/run6/6transmon/ef_studies_pre_science_run" # for run 6 pre-science run data

# To re-make and save RPM RR plots
# outerFolder_rpm_qtemps_plots_RR_run6 = "/exp/cosmiq/data/home/cosmiq/Analysis/acolonce/QTemperatures/Plots/Plots_RR"
outerFolder_rpm_qtemps_plots_RR_run6 = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Plots_RR"
# For RPM Analysis
# outerFolder_qtemps_plots_run6 = "/exp/cosmiq/data/home/cosmiq/Analysis/acolonce/QTemperatures/Plots" # Inside each analysis function, a subfolder will be defined
outerFolder_rpm_qtemps_plots_run6 = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots" # Inside each analysis function, a subfolder will be defined
# For London Penetration Depth analysis, which is done on run 6 temperature sweep data. This is where we save the plots:
outerFolder_london_path = "/exp/cosmiq/data/home/cosmiq/Analysis/acolonce/QTemperatures/London_Penetration_Depth"

# Which RPM qubit temperature data do you want to look at? List here key words in the substudy name
# For the heater temperature sweep:
# filter_keywords_sciencerun = ['source_off_temperature_sweep']

# For source on and source off:
# filter_keywords_sciencerun = ['source_off', 'source_on']

# Specifically to look at source off data for run 6: science-run data as well as pre-science-run data
filter_keywords_sciencerun6_rpm = ['source_off']
filter_keywords_presciencerun6_rpm = ['q_temperatures_efRabi'] # no source was present, although not specified in the substudy name.

#-----------------------------------------------------------------------run 7------------------------------------------------------------
# Base path of where the data is stored up to the Study Name (round_robin_benchmark)
base_dir_run7_rpm = "/exp/cosmiq/data/QUIET/QICK_data/run7/6transmon/round_robin_benchmark"

# for 24hr AB data
target_dates_qtemps_RPM_run7 = ["2025-07-19", "2025-07-20"]

# To re-make and save RPM RR plots
outerFolder_rpm_qtemps_plots_RR_run7 = "/data/QICK_data/run7/6transmon/round_robin_benchmark/AB_tests_data/benchmark_analysis_plots/RPM_RR_plots"
#
# For RPM Analysis
outerFolder_rpm_qtemps_plots_run7 = "/data/QICK_data/run7/6transmon/round_robin_benchmark/AB_tests_data/benchmark_analysis_plots/q_temperatures_plots" # Inside each analysis function, a subfolder will be defined

# Substudy name on the file path, doesn't have to be exact, it will look for these key terms in the folder name
filter_keywords_run7_rpm = ['AB_tests_data']

#-------------------------------------------------------------------------------- Assign func variables depending on run number ---------------------------------------------------------------------------
if run_num == 4: # No RPM data for this run, only ssf analysis can be done
    analysis_qubits = [0, 1, 2, 3, 4, 5]
    base_dir_rpm= ""
    filter_keywords_rpm= []
    outerFolder_rpm_qtemps_plots_RR= ""
    outerFolder_qtemps_plots_rpm = ""
    target_dates_qtemps_RPM = ""
elif run_num == 5: # No RPM data for this run, only ssf analysis can be done
    analysis_qubits = [0, 1, 2, 3, 4, 5]
    base_dir_rpm= ""
    filter_keywords_rpm= []
    outerFolder_rpm_qtemps_plots_RR= ""
    outerFolder_qtemps_plots_rpm = ""
    target_dates_qtemps_RPM = ""
elif run_num == 6: # We have science-run data as well as pre-science-run data available
    analysis_qubits = [0, 4]
    base_dir_rpm= base_dir_sciencerun6_rpm
    filter_keywords_rpm= filter_keywords_sciencerun6_rpm
    outerFolder_rpm_qtemps_plots_RR= outerFolder_rpm_qtemps_plots_RR_run6
    outerFolder_qtemps_plots_rpm = outerFolder_rpm_qtemps_plots_RR_run6
    target_dates_qtemps_RPM = target_dates_qtemps_RPM_sciencerun
    if pre_sciencerun6_data: # if True, it means you also want to analyze or incorporate pre-science-run data from run 6
        base_dir_rpm2 = base_dir_pre_sciencerun6_rpm
        filter_keywords_rpm2 = filter_keywords_presciencerun6_rpm
        target_dates_qtemps_RPM2 = target_dates_qtemps_RPM_presciencerun
elif run_num == 7:
    analysis_qubits = [0, 1, 2, 3, 4, 5]
    base_dir_rpm= base_dir_run7_rpm
    filter_keywords_rpm= filter_keywords_run7_rpm
    outerFolder_rpm_qtemps_plots_RR= outerFolder_rpm_qtemps_plots_RR_run7
    outerFolder_qtemps_plots_rpm = outerFolder_rpm_qtemps_plots_run7
    target_dates_qtemps_RPM = target_dates_qtemps_RPM_run7
else:
    raise ValueError("You must choose run_num = 4, 5, 6 or 7. Otherwise, define a section for your run of interest.")

############################################################################## SSF Set up #######################################################################################################################
#-----------------------------------------------------------------------run 4------------------------------------------------------------
base_dir_run4_ssf = "/exp/cosmiq/data/QUIET/QICK_data/run4/6transmon/folders_with_SSF_data_entire_run4"
target_dates_ssf_run4 = ["2025-07-19", "2025-07-20"] # these are dummy values, substitute with dates you want to analyze
filter_keywords_run4_ssf = ['ssf_data_and_readoutopt'] # used to search for substudies with this key word
path_saveplots_fits_run4_ssf = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Gaussian_Fits_run4" # where to save ssf plots to check gaussian fits
path_saveplots_ssf_qtemps_vsT_run4 = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Qtemps_vs_Time_run4" # to save qubit temps vs time via ssf methods

#-----------------------------------------------------------------------run 5------------------------------------------------------------
base_dir_run5_ssf = "/exp/cosmiq/data/QUIET/QICK_data/run5/6transmon/Official_Round_Robin_Data_run5"
target_dates_ssf_run5 = ["2025-07-19", "2025-07-20"] # these are dummy values, substitute with dates you want to analyze
filter_keywords_run5_ssf = ['CoolDown_Dec9_to_Dec20'] # used to search for substudies with this key word. another option is "warmUp_Dec20"
path_saveplots_fits_run5_ssf = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Gaussian_Fits_run5" # where to save ssf plots to check gaussian fits
path_saveplots_ssf_qtemps_vsT_run5 = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Qtemps_vs_Time_run5" # to save qubit temps vs time via ssf methods

#-----------------------------------------------------------------------run 6------------------------------------------------------------
base_dir_sciencerun6_ssf = "/exp/cosmiq/data/QUIET/QICK_data/run6/6transmon/TLS_Comprehensive_Study" # for QUIET run 6 science run data
base_dir_presciencerun6_ssf = "/exp/cosmiq/data/QUIET/QICK_data/run6/6transmon/ef_studies_pre_science_run"
target_dates_qtemps_SSF_sciencerun6 = [
    "2025-04-16",
    "2025-04-17",
    "2025-04-18",
    "2025-04-19",
    "2025-04-20",
    "2025-04-21", #starts source on (Co)
    "2025-04-22",
    "2025-04-23", #switched source (to Cs)
    "2025-04-24",
    "2025-04-25",
    "2025-04-26",
    "2025-04-27",
    "2025-04-28", #Cs source moved closer
    "2025-04-29",
    "2025-04-30",
    "2025-05-01",
    "2025-05-02",
    "2025-05-03",
    "2025-05-04", # Cs source removed. No sources in Cleanroom.
    "2025-05-05",
    "2025-05-06",
    "2025-05-07",
    "2025-05-08",
    "2025-05-09",
    "2025-05-10",
    "2025-05-11",
    "2025-05-12",
    "2025-05-13",
    "2025-05-14",
    "2025-05-15",
    "2025-05-16",
    "2025-05-20",
    "2025-05-21",
    "2025-05-28",
    "2025-05-29",
    "2025-05-31",
    "2025-06-01" # Last Science run data
    ]
target_dates_qtemps_SSF_presciencerun6 = ["2025-07-19", "2025-07-20"] #these are dummy values, substitute with dates you want to analyze
filter_keywords_sciencerun6_ssf = ['source_off', 'source_on'] # used to search for substudies with this key word
filter_keywords_presciencerun6_ssf = ['q_temperatures_efRabi'] # we took ge ssf data during the RR part prior to RPM measurements
path_saveplots_fits_run6_ssf = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Gaussian_Fits_run6" # where to save ssf plots to check gaussian fits
path_saveplots_ssf_qtemps_vsT_run6 = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Qtemps_vs_Time_run6" # to save qubit temps vs time via ssf methods

#-----------------------------------------------------------------------run 7------------------------------------------------------------
base_dir_run7_ssf = "/exp/cosmiq/data/QUIET/QICK_data/run7/6transmon/round_robin_benchmark"
target_dates_ssf_run7 = ["2025-07-19", "2025-07-20"]# for 24hr AB data
filter_keywords_run7_ssf = ['AB_tests_data'] # used to search for substudies with this key word
path_saveplots_fits_run7_ssf = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Gaussian_Fits_run7" # where to save ssf plots to check gaussian fits
path_saveplots_ssf_qtemps_vsT_run7 = "/exp/cosmiq/data/home/cosmiq/Analysis_on1hw_temporary/acolonce/QTemperatures/Plots/Qtemps_SSFmethod/Qtemps_vs_Time_run7" # to save qubit temps vs time via ssf methods

#------------------------------------------------------------------------------ Assign func variables depending on run number ---------------------------------------
if run_num == 4:
    analysis_qubits = [2, 3]  # we only have ssf data for Q3 and Q4 for this run.
    base_dir_ssf = base_dir_run4_ssf
    target_dates_ssf= target_dates_ssf_run4
    filter_keywords_ssf = filter_keywords_run4_ssf
    path_saveplots_fits_ssf = path_saveplots_fits_run4_ssf
    path_saveplots_ssf_qtemps_vsT = path_saveplots_ssf_qtemps_vsT_run4
elif run_num == 5:
    analysis_qubits = [0, 1, 2, 3, 4, 5]  # we have ssf data for all qubits in run 5
    base_dir_ssf = base_dir_run5_ssf
    target_dates_ssf = target_dates_ssf_run5
    filter_keywords_ssf= filter_keywords_run5_ssf
    path_saveplots_fits_ssf = path_saveplots_fits_run5_ssf
    path_saveplots_ssf_qtemps_vsT = path_saveplots_ssf_qtemps_vsT_run5
elif run_num == 6:
    analysis_qubits = [0, 4]
    base_dir_ssf = base_dir_sciencerun6_ssf
    target_dates_ssf = target_dates_qtemps_SSF_sciencerun6
    filter_keywords_ssf = filter_keywords_sciencerun6_ssf
    if pre_sciencerun6_data:  # If True, include pre-science-run data
        base_dir_ssf2 = base_dir_presciencerun6_ssf
        target_dates_ssf2 = target_dates_qtemps_SSF_presciencerun6
        filter_keywords_ssf2 = filter_keywords_presciencerun6_ssf
    path_saveplots_fits_ssf = path_saveplots_fits_run6_ssf
    path_saveplots_ssf_qtemps_vsT = path_saveplots_ssf_qtemps_vsT_run6
elif run_num == 7:
    analysis_qubits = [0, 1, 2, 3, 4, 5]
    base_dir_ssf = base_dir_run7_ssf
    target_dates_ssf = target_dates_ssf_run7
    filter_keywords_ssf = filter_keywords_run7_ssf
    path_saveplots_fits_ssf = path_saveplots_fits_run7_ssf
    path_saveplots_ssf_qtemps_vsT = path_saveplots_ssf_qtemps_vsT_run7
else:
    raise ValueError("You must choose run_num = 4, 5, 6 or 7. Otherwise, define a section for your run of interest.")

############################################################################### Qubit temperature calculations via rabi population measurements #####################################################
if analysis_flags["replot_RPMs"]:
    substudies = extract_substudies(base_dir_rpm, filter_keywords_rpm, exclude_temp_sweeps)
    _ = prep_rpmdata_with_aggregator(
        top_folder_path=base_dir_rpm,
        substudy_list=substudies,
        tot_num_of_qubits=tot_num_of_qubits,
        analysis_qubits=analysis_qubits,
        mindataset=min(target_dates_qtemps_RPM) if target_dates_qtemps_RPM else None,
        maxdataset=max(target_dates_qtemps_RPM) if target_dates_qtemps_RPM else None,
        verbose=verbose,
        plot=replot_RPMs,
        outerFolder=outerFolder_rpm_qtemps_plots_RR)

if qtemp_method_flags["Qtemps_viaRPM"]:

    substudies = extract_substudies(base_dir_rpm, filter_keywords_rpm, exclude_temp_sweeps)

    combined_qtemp_data = prep_rpm_qtemps_with_aggregator(
        top_folder_path=base_dir_rpm,
        substudy_list=substudies,
        tot_num_of_qubits=tot_num_of_qubits,
        analysis_qubits=analysis_qubits,  # same qubit set you analyzed before
        mindataset=min(target_dates_qtemps_RPM) if target_dates_qtemps_RPM else None,
        maxdataset=max(target_dates_qtemps_RPM) if target_dates_qtemps_RPM else None,
        verbose=get_qtemp_data)

    if pre_sciencerun6_data:
        substudies2 = extract_substudies(base_dir_rpm2, filter_keywords_rpm2, exclude_temp_sweeps)
        combined_qtemp_data2 = prep_rpm_qtemps_with_aggregator(
            top_folder_path=base_dir_rpm2,
            substudy_list=substudies2,
            tot_num_of_qubits=tot_num_of_qubits,
            analysis_qubits=analysis_qubits,
            mindataset=min(target_dates_qtemps_RPM2) if target_dates_qtemps_RPM2 else None,
            maxdataset=max(target_dates_qtemps_RPM2) if target_dates_qtemps_RPM2 else None,
            verbose=get_qtemp_data)
        combined_qtemp_data += combined_qtemp_data2
    #----------------------------------------------------------------------- RPM Analysis -------------------------------------------------------------------------
    if analysis_flags["Qtemps_vs_time_viaRPM"]:
        # ------------------------------------------------------------------- Qubit temperatures vs time via RPMs ----------------------------------------------------
        plot_qubit_temperatures_vs_time_RPMs(combined_qtemp_data, outerFolder_qtemps_plots_rpm, num_qubits=tot_num_of_qubits,
                                                         yaxis_min=40, yaxis_max=950, rel_err_cutoff=0.4,
                                                         restrict_time_xaxis=False,
                                                         plot_extra_event_lines=False, rad_events_plot_lines=False,
                                                         plot_error_bars=True, fit_to_line=False,
                                                         average_per_heater_step=False)

    if analysis_flags["Qtemps_hists_viaRPM"]:
        # ----------------------------------------------------------------- Histograms of Qubit temperatures (via RPMs) -----------------------------------------------
        plot_qubit_temperature_histograms_RPMs(combined_qtemp_data, outerFolder_qtemps_plots_rpm, num_qubits=tot_num_of_qubits, rel_err_cutoff=0.4)

    if analysis_flags["Pe_vs_time_viaRPM"]:
        #------------------------------------------------------------ Excited state populations (P_e) vs time (via RPMs) ----------------------------------------
        # No rel_err_cutoff implemented yet in this analysis
        date_times, pe_values, pe_err = qtemps_rpm_pe_times_helper(combined_qtemp_data, num_qubits=tot_num_of_qubits)

        scatter_plot_vs_time_with_fit_errs(date_times=date_times, y_data=pe_values, fit_err=pe_err, number_of_qubits=tot_num_of_qubits,
            y_data_name='Thermal Population (Pe)', save_name='Pe', save_folder_path=outerFolder_qtemps_plots_rpm, y_label='Pe',
            final_figure_quality=figure_quality)
    
    if analysis_flags["qtemps_Pe_vs_time_viaRPM"]:
        #---------------------------------------------------------- Qubit temp and P_e vs time in the same plot (via RPMs) ------------------------------------
        # No rel_err_cutoff implemented yet in this analysis
        plot_qubit_temp_and_pe_vs_time_RPMs(combined_qtemp_data, tot_num_of_qubits, outerFolder_qtemps_plots_rpm)
    #
    if analysis_flags["qtemps_Pe_gefreq_vs_time_viaRPM"]:
        #---------------------------------------------------- Qubit temp, P_e, and g-e qubit freq vs time in the same plot (via RPMs) --------------------------
        # No rel_err_cutoff implemented yet in this analysis
        plot_qubit_temp_pe_freq_vs_time_RPMs(combined_qtemp_data, tot_num_of_qubits, outerFolder_qtemps_plots_rpm)


############################################################### Qubit temperature calculations via SSF measurements #################################################
#-------------------------------------------------------------- Process and pair up the ssf and g-e qubit spec data -------------------------------------------------
if qtemp_method_flags["Qtemps_viaSSF_ge_thresh"] or qtemp_method_flags["Qtemps_viaSSF_gmeans_thresh"] or qtemp_method_flags["Qtemps_viaSSF_with_fallback"]:

    method_one = qtemp_method_flags["Qtemps_viaSSF_gmeans_thresh"]
    method_two = qtemp_method_flags["Qtemps_viaSSF_ge_thresh"]
    method_three = qtemp_method_flags["Qtemps_viaSSF_with_fallback"]

    if (method_one + method_two + method_three) != 1:  # True==1, False==0
        raise ValueError("You must set *only one* of these to True: Qtemps_viaSSF_gmeans_thresh, Qtemps_viaSSF_ge_thresh or Qtemps_viaSSF_with_fallback. Please pick one and try again.")

    substudies_ssf = extract_substudies(base_dir_ssf, filter_keywords_ssf, exclude_temp_sweeps)

    pairs_info = process_ssf_and_qfreq_data_qtemps(
        top_folder_path=base_dir_ssf,  # root folder that contains your substudies
        substudy_list=substudies_ssf,
        analysis_qubits=analysis_qubits,  # list like [0,1,2] or None for all
        mindataset=min(target_dates_ssf) if target_dates_ssf else None,  # "YYYY-MM-DD_HH-MM-SS" or None
        maxdataset=max(target_dates_ssf) if target_dates_ssf else None,
        tolerance_seconds=10,  # pairing window between SSF and QSpec files
        ssf_method="max_contrast",  # "max_contrast" (traditional qick method) " or "gauss2" (double gaussian fit)
        ssf_numbins=55,  # only used by SSF
        verbose=True)

    if pre_sciencerun6_data:
        substudies_ssf_presciencerun = extract_substudies(base_dir_ssf2, filter_keywords_ssf2, exclude_temp_sweeps)
        pairs_info_pre = process_ssf_and_qfreq_data_qtemps(
        top_folder_path=base_dir_ssf2,  # root folder that contains your substudies
        substudy_list=substudies_ssf_presciencerun,
        analysis_qubits=analysis_qubits,  # list like [0,1,2] or None for all
        mindataset=min(target_dates_ssf2) if target_dates_ssf2 else None,  # "YYYY-MM-DD_HH-MM-SS" or None
        maxdataset=max(target_dates_ssf2) if target_dates_ssf2 else None,
        tolerance_seconds=10,  # pairing window between SSF and QSpec files
        ssf_method="max_contrast",  # "max_contrast" (traditional qick method) " or "gauss2" (double gaussian fit)
        ssf_numbins=55,  # only used by SSF
        verbose=True)

        # Merge dicts by qubit, preserving lists of pairs
        for q, entries in pairs_info_pre.items():
            pairs_info.setdefault(q, []).extend(entries)
#     # ------------------------------------------------------------------- Calculate Qubit Temperatures ----------------------------------------------------------------------------
    if qtemp_method_flags["Qtemps_viaSSF_gmeans_thresh"]: # Default method of the function - fits only PREPARED GROUND STATE SSF data to a double gaussian ; threshold = midpoint of the two gaussian means
        all_qubit_temps, all_qubit_times, all_qubit_temps_errs, fit_results  = run_ssf_qtemps(pairs_info, tot_num_of_qubits, limit_temp_k=0.8, use_gessf_thresh_only = False, fallback_to_threshold = False)
    elif qtemp_method_flags["Qtemps_viaSSF_ge_thresh"]: # Fits both GROUND STATE and PREPARED EXCITED STATE SSF data to a double gaussian ; threshold = midpoint of the two gaussian means
        all_qubit_temps, all_qubit_times, all_qubit_temps_errs, fit_results  = run_ssf_qtemps(pairs_info, tot_num_of_qubits, limit_temp_k=0.8, use_gessf_thresh_only = True, fallback_to_threshold = False)
    elif qtemp_method_flags["Qtemps_viaSSF_with_fallback"]: # Uses Default method and if the fit fails it falls back to the method that fits both GROUND STATE and PREPARED EXCITED STATE SSF data to a double gaussian
        all_qubit_temps, all_qubit_times, all_qubit_temps_errs, fit_results  = run_ssf_qtemps(pairs_info, limit_temp_k=0.8, use_gessf_thresh_only = False, fallback_to_threshold = True)

#     #---------------------------------------------------------------------------- SSF Qubit Temps Analysis -------------------------------------------------------------------------
#     #------------------------------------------------------------------ Temperatures vs Time Scatter Plot --------------------------------------------------------------------------
    if analysis_flags["Qtemps_vs_time_viaSSF"]:
        plot_qubit_temperatures_vs_time_ssf(all_qubit_temps, all_qubit_times, all_qubit_temps_errs, path_saveplots_ssf_qtemps_vsT, rel_err_cutoff = 0.4, plot_error_bars = True)
#     #--------------------------------------------------------------------------- SSF Temperature Histograms --------------------------------------------------------------------------------------
    if analysis_flags["Qtemps_hists_viaSSF"]:
        plot_all_qubits_hist_ssf(all_qubit_temps, all_qubit_temps_errs, path_saveplots_ssf_qtemps_vsT, bins=30, rel_err_cutoff = 0.4)
#     #------------------------------------------------------------ Check General SSF Double Gaussian Fits and g-e threshold ---------------------------------------------------------
    if analysis_flags["ge_thresh_check_ssf"]:
        thresh_results = plot_ssf_ge_thresh(pairs_info=pairs_info, plotting_path=path_saveplots_fits_ssf)
#
#     #---------------------------------------------------- Check population threshold for Qubit Temperature Calcs via both SSF methods ----------------------------------------------
    if analysis_flags["Threshold_Check_Qtemps_viaSSF"]:
        for q_key, recs in fit_results.items():
            # path_saveplots/Q1, Q2, etc.
            qubit_folder = os.path.join(path_saveplots_fits_ssf, f"Q{q_key+1}")
            os.makedirs(qubit_folder, exist_ok=True)
            # Make a date-stamped subfolder
            date_str = datetime.datetime.now().strftime("%Y-%m-%d")
            made_on_folder = os.path.join(qubit_folder, f"made_on_{date_str}")
            os.makedirs(made_on_folder, exist_ok=True)

            for rec in recs:
                uses_gethr = rec.get("used_gessf_thresh_only", False) #Looks up the key "uses_ssf_data_threshold" in the result dictionary. If it's missing (or False), the code did not use the SSF threshold.
                used_fb = rec.get("used_fallback_method", False) # similar check for fall back option

                if not uses_gethr and not used_fb: #if 'uses_gessf_data_threshold' was False or used_fallback_method was False / not used
                    # plots the double-gaussian fits on the ground state data and shows where the population threshold was set (midpoint of the two means)
                    plot_gaussians_ssf_qtemps(q_key, made_on_folder, rec["ig_new"], rec["ground_data"], rec["excited_data"], rec["ground_gaussian"],
                                                        rec["excited_gaussian"], rec["pop_threshold"], rec["temperature_mK"], rec["dataset"], rec["weights"],
                                                        rec["sigmas"], rec["means"])
                else:
                    # plots the g-e threshold and only the ground state data to show how the g-e threshold was used to determine Pg and Pe
                    plot_threshold_split_geSSF(q_key, rec, made_on_folder)
#
# ####################################### SSF qubit temps analysis WITHOUT pre-built sklearn.mixture.GaussianMixture double gaussian fitting functions ##########################################
if non_prebuilt_ana_flags["Qtemps_chi2_hists_viaSSF"]:
    print('This analysis is still being developed. Stay tuned.')
# ##################################################### Combined Qubit Temperature Analyses (RPM + SSF) ##########################################################
if qtemp_method_flags["combined_studies_qtemps"]:
    # ----------- Get Qubit temperature results via RPMs
    substudies = extract_substudies(base_dir_rpm, filter_keywords_rpm, exclude_temp_sweeps)
    all_files_Qtemp_results_RPMs = prep_rpm_qtemps_with_aggregator(
        top_folder_path=base_dir_rpm,
        substudy_list=substudies,
        tot_num_of_qubits=tot_num_of_qubits,
        analysis_qubits=analysis_qubits,  # same qubit set you analyzed before
        mindataset=min(target_dates_qtemps_RPM) if target_dates_qtemps_RPM else None,
        maxdataset=max(target_dates_qtemps_RPM) if target_dates_qtemps_RPM else None,
        verbose=get_qtemp_data)

    if pre_sciencerun6_data:
        substudies2 = extract_substudies(base_dir_rpm2, filter_keywords_rpm2, exclude_temp_sweeps)
        all_files_Qtemp_results_RPMs2 = prep_rpm_qtemps_with_aggregator(
            top_folder_path=base_dir_rpm2,
            substudy_list=substudies2,
            tot_num_of_qubits=tot_num_of_qubits,
            analysis_qubits=analysis_qubits,
            mindataset=min(target_dates_qtemps_RPM2) if target_dates_qtemps_RPM2 else None,
            maxdataset=max(target_dates_qtemps_RPM2) if target_dates_qtemps_RPM2 else None,
            verbose=get_qtemp_data)
        all_files_Qtemp_results_RPMs += all_files_Qtemp_results_RPMs2

    # ----------- Get Qubit temperature results via SSF g-e threshold method and SSF g-state double gaussian threshold method
    substudies_ssf = extract_substudies(base_dir_ssf, filter_keywords_ssf, exclude_temp_sweeps)

    pairs_info = process_ssf_and_qfreq_data_qtemps(
        top_folder_path=base_dir_ssf,  # root folder that contains your substudies
        substudy_list=substudies_ssf,
        analysis_qubits=analysis_qubits,  # list like [0,1,2] or None for all
        mindataset=min(target_dates_ssf) if target_dates_ssf else None,  # "YYYY-MM-DD_HH-MM-SS" or None
        maxdataset=max(target_dates_ssf) if target_dates_ssf else None,
        tolerance_seconds=10,  # pairing window between SSF and QSpec files
        ssf_method="max_contrast",  # "max_contrast" (traditional qick method) " or "gauss2" (double gaussian fit)
        ssf_numbins=55,  # only used by SSF
        verbose=True)

    if pre_sciencerun6_data:
        substudies_ssf_presciencerun = extract_substudies(base_dir_ssf2, filter_keywords_ssf2, exclude_temp_sweeps)
        pairs_info_pre = process_ssf_and_qfreq_data_qtemps(
            top_folder_path=base_dir_ssf2,  # root folder that contains your substudies
            substudy_list=substudies_ssf_presciencerun,
            analysis_qubits=analysis_qubits,  # list like [0,1,2] or None for all
            mindataset=min(target_dates_ssf2) if target_dates_ssf2 else None,  # "YYYY-MM-DD_HH-MM-SS" or None
            maxdataset=max(target_dates_ssf2) if target_dates_ssf2 else None,
            tolerance_seconds=10,  # pairing window between SSF and QSpec files
            ssf_method="max_contrast",  # "max_contrast" (traditional qick method) " or "gauss2" (double gaussian fit)
            ssf_numbins=55,  # only used by SSF
            verbose=True)

        # Merge dicts by qubit, preserving lists of pairs
        for q, entries in pairs_info_pre.items():
            pairs_info.setdefault(q, []).extend(entries)

    all_qubit_temps_g, all_qubit_times_g, all_qubit_temps_errs_g, fit_results_g  = run_ssf_qtemps(pairs_info, limit_temp_k=0.95, use_gessf_thresh_only = False, fallback_to_threshold = False)
    all_qubit_temps_ge, all_qubit_times_ge, all_qubit_temps_errs_ge, fit_results_ge = run_ssf_qtemps(pairs_info, limit_temp_k=0.95, use_gessf_thresh_only=True, fallback_to_threshold=False)
#
#     # ------------ Qubit temperatures vs Time using all three methods
    if comb_analysis_flags["Qtemps_vs_time_comb_separate_plts"]:
        # Plots two rows (one for each qubit) and 3 columns (one for each method)
        Qtemps_vs_time_comb_methods(all_qubit_temps_g, all_qubit_times_g, all_qubit_temps_errs_g, all_qubit_temps_ge, all_qubit_times_ge, all_qubit_temps_errs_ge,
                                                    outerFolder_qtemps_plots_rpm, all_files_Qtemp_results_RPMs, tot_number_of_qubits = tot_num_of_qubits, restrict_time_xaxis = False, plot_extra_event_lines = False,
                                                   rad_events_plot_lines = False, plot_error_bars = True)
    if comb_analysis_flags["Qtemps_vs_time_comb_single_plt"]:
        # Plots two rows (one for each qubit) and 1 column (all methods in a single plot)
        Qtemps_vs_time_comb_2subplts(all_qubit_temps_g, all_qubit_times_g, all_qubit_temps_ge, all_qubit_times_ge, outerFolder_qtemps_plots_rpm, tot_num_of_qubits,
                                                     all_files_Qtemp_results_RPMs, restrict_time_xaxis = False, plot_extra_event_lines = False, rad_events_plot_lines = False)
#
#     #----------- Thermal Populations vs Time using all three methods
    if comb_analysis_flags["Pe_vs_time_comb_separate_plts"]:
        # Plots two rows (one for each qubit) and 3 columns (one for each method)
        Pe_vs_time_comb_methods(all_files_Qtemp_results_RPMs, fit_results_g, fit_results_ge, outerFolder_qtemps_plots_rpm,
                                                 restrict_time_xaxis = False, plot_extra_event_lines = False, rad_events_plot_lines = False)
    if comb_analysis_flags["Pe_vs_time_comb_single_plt"]:
        # Plots two rows (one for each qubit) and 1 column (all methods in a single plot)
        Pe_vs_time_comb_2subplts(all_files_Qtemp_results_RPMs, fit_results_g, fit_results_ge, outerFolder_qtemps_plots_rpm,
                                     restrict_time_xaxis = False, plot_extra_event_lines = False, rad_events_plot_lines = False)

# #################################################### London Penetration Analysis ##########################################################
# if london_flags["get_qfreqs_resfreqs_qtemps"]: # There was no "pre-science-run" data for this analysis, since the relevant data is the science run heater temperature sweep data
#     #--------------------------------------Get RPM qubit temps, qfreqs and res freqs, etc. -----------------------
#     RPM_calcs = RPMTempCalcAndPlots(figure_quality, tot_num_of_qubits, save_figs)
#     qfreqs_resfreqs_qtemps_data = RPM_calcs.run_RPMqtemps(base_dir, target_dates_qtemps_RPM, filter_keywords, fit_saved, signal,
#                                                   run_name, run_num, tot_num_of_qubits, tot_num_of_qubits,
#                                                   outerFolder_qtemps_plots_RR, replot_RPMs, get_qtemp_data, get_london_data,
#                                                   figure_quality, save_figsRR, exclude_temp_sweeps, passing_pre_sciencerun_data = False)
#     # ----------------------------Dump RPM qubit temps, qfreqs and res freqs, etc in excel spreadhseet -----------------------
#     # These are not used in the definitions that follow, are just needed to re-initialize the class
#     outerFolder = ""
#     outerFolder_qtemps_data = ""
#     date_string = ""
#     RPM_plotter = PlotRR_noQick(date_string, figure_quality, save_figs, fit_saved, signal, run_name, tot_num_of_qubits, outerFolder, outerFolder_qtemps_plots_rpm, outerFolder_qtemps_data)
#     RPM_plotter.save_RPM_qtemp_data_to_excel(qfreqs_resfreqs_qtemps_data, outerFolder_london_path, run_num, FRIDGE)
#     del RPM_calcs