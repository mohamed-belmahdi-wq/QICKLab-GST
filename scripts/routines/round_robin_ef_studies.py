import os
import numpy as np
import datetime, json, pathlib
import time

from qicklab import (ResonanceSpectroscopyMeasurementGE, ResonanceSpectroscopyMeasurementEF, SingleShotMeasurementGE, QubitSpectroscopyMeasurementGE, QubitSpectroscopyMeasurementEF, AmplitudeRabiMeasurementGE,
                     AmplitudeRabiMeasurementEF, T1Measurement, QubitSpectroscopyMeasurementFtoRes, SingleShotMeasurementGEF) # GEF_SSF_ANALYSIS needs to be fixed by Arianna during qicklab Analysis stage

from qicklab import (GEF_SSF_ANALYSIS, mask_gain_res, make_experiment_folders, create_data_dict, load_system_config, configure_logging, process_experiment_config, save_to_h5)

################################################ Run Configurations ####################################################
num_data_rounds = 1
save_r = 1            # how many rounds to save after
signal = 'None'       #'I', or 'Q' depending on where the signal is (after optimization). Put'None' if no optimization
save_figs = True    # save plots for everything as you go along the RR script?
fig_quality = 200
live_plot = False      # for live plotting do "visdom" in comand line and then open http://localhost:8097/ on firefox
fit_data = True      # fit the data here and save or plot the fits?
save_data_h5 = True   # save the data of the measurements you are taking to h5 files?
thresholding = False
list_of_all_qubits = [0, 1, 2, 3, 4, 5] # All the available qubits
Qs_to_look_at = [0] #only list the qubits you want to do the RR for
verbose = False
unmask = True
increase_qubit_reps = False #if you want to increase the reps for a qubit, set to True
qubit_to_increase_reps_for = 0 #only has impact if previous line is True
multiply_qubit_reps_by = 2 #only has impact if the line two above is True

increase_qubit_steps_ef = False #if you want to increase the steps for all qubits, set to True, if you only want to set it to true for 1 qubit, see e-f qubit spec section
increase_steps_to_ef = 600
debug_mode = False

# set which of the following measurements you would like to take
run_flags = {"res_spec_ge": True, "q_spec_ge": True, "rabi_ge": True, "res_spec_ef": True, "q_spec_ef": True,
             "ss_gef": True, "ss_gef_fstate": True, "rabi_ef": True, "t1_ge": False, "t1_gf": False, "t1_ef": False,
             "FtoRes_Spec": False}

################################################ optimization outputs ##################################################
res_leng_vals = [4.3, 5, 5, 6.1, 4.5, 9]
res_gain = [0.9600, 1, 0.7200, 0.5733, 0.96, 0.55]
freq_offsets = [-0.05, -0.19, -0.19, 0.15, -0.2, -0.05]

################################################## Expt config #####################################################
# Get the config from the json file, do a simple processing to reference the VNA values from the config and return that
expt_cfg_unprocessed = json.loads(pathlib.Path('../configs/QUIET/measurement_config.json').read_text())['expt_cfg']
expt_cfg = process_experiment_config(expt_cfg_unprocessed)
number_of_qubits = expt_cfg_unprocessed["tot_num_of_qubits"]

################################################ Data Saving Setup ##################################################
run_name = 'run7'
device_name = '6transmon'
study = 'round_robin_benchmark'
sub_study = 'junkyard'
substudy_txt_notes = ('FH Spec Study. We will move the source about 50cm away from the fridge')#('Active Reset Test')##('round robin with relax delays of 1000us for T1 and T2 measurements.')#('Active Reset Test')#('Normal Round Robin during cooldown, now everything works properly, set debug to false to run

## Make the folder structure and save the notes
opt_folder, data_folder, doc_folder = make_experiment_folders(run_name, device_name, study, sub_study, substudy_txt_notes)
###################################################### RR #############################################################
log_file = os.path.join(doc_folder, "round_robin_ef_studies_script.log")
rr_logger = configure_logging(log_file)

# Define what to save to h5 files
res_keys = ['Dates', 'freq_pts', 'freq_center', 'Amps', 'Found Freqs', 'Round Num', 'Batch Num', 'Exp Config',
            'Syst Config']
qspec_keys = ['Dates', 'I', 'Q', 'Frequencies', 'I Fit', 'Q Fit', 'Round Num', 'Batch Num','Recycled QFreq',
              'Exp Config', 'Syst Config', 'qubit_fit_error', 'qubit_fwhm']

rabi_keys = ['Dates', 'I', 'Q', 'Gains', 'Fit', 'Round Num', 'Batch Num', 'Exp Config', 'Syst Config', 'pi_amp', 'Ishots', 'Qshots']

res_keys_ef = ['Dates', 'freq_pts', 'freq_center', 'Amps', 'Found Freqs', 'Round Num', 'Batch Num', 'Exp Config',
            'Syst Config',  'efpi_amp', 'efIshots', 'efQshots']
qspec_keys_ef = ['Dates', 'I', 'Q', 'Frequencies', 'I Fit', 'Q Fit', 'Round Num', 'Batch Num','Recycled QFreq',
              'Exp Config', 'Syst Config', 'ef_qubit_fit_err', 'ef_qubit_fwhm']
rabi_keys_ef = ['Dates', 'I', 'Q', 'Gains', 'Fit', 'Round Num', 'Batch Num', 'Exp Config', 'Syst Config']
ss_keys_gef = ['Fidelity', 'Angle_ge', 'Dates', 'I_g', 'Q_g', 'I_e', 'Q_e', 'I_f', 'Q_f', 'Round Num', 'Batch Num', 'Exp Config',
           'Syst Config']
t1_keys = ['T1', 'Errors', 'Dates', 'I', 'Q', 'Delay Times', 'Fit', 'Round Num', 'Batch Num', 'Exp Config',
           'Syst Config', 'T1_Ishots', 'T1_Qshots']

#initialize a dictionary to store those values
res_data_ge = create_data_dict(res_keys, save_r, list_of_all_qubits)
qspec_data_ge = create_data_dict(qspec_keys, save_r, list_of_all_qubits)
rabi_data_ge = create_data_dict(rabi_keys, save_r, list_of_all_qubits)
t1_data_ge = create_data_dict(t1_keys, save_r, list_of_all_qubits)
res_data_ef = create_data_dict(res_keys_ef, save_r, list_of_all_qubits)
qspec_data_ef = create_data_dict(qspec_keys_ef, save_r, list_of_all_qubits)
rabi_data_ef = create_data_dict(rabi_keys_ef, save_r, list_of_all_qubits)
t1_data_gf = create_data_dict(t1_keys, save_r, list_of_all_qubits)
t1_data_ef = create_data_dict(t1_keys, save_r, list_of_all_qubits)
ss_data_gef = create_data_dict(ss_keys_gef, save_r, list_of_all_qubits)

batch_num=0
j = 0
angles=[]

qubit_freqs_ge = np.zeros(6)
qubit_freqs_ef = np.zeros(6)
res_freq_ge = np.zeros(6)

while j < num_data_rounds:
    j += 1
    for QubitIndex in Qs_to_look_at:
        #Get the config for this qubit
        system_config = load_system_config('Box', DAC_attenuator1 = 5,
                                           DAC_attenuator2 = 10, ADC_attenuator = 10, config_dir='../../config/QUIET/',
                                           config_file='system_config.json')
        #Mask out all other resonators except this one
        res_gains =mask_gain_res(QubitIndex, IndexGain=res_gain[QubitIndex])
        system_config['readout_cfg']['res_gain_ge'] = res_gains
        system_config['readout_cfg']['res_gain_ef'] = res_gains
        system_config['readout_cfg']['res_length'] = res_leng_vals[QubitIndex]

        ################################################# g-e Res spec ####################################################
        if run_flags["res_spec_ge"]:

            res_spec = ResonanceSpectroscopyMeasurementGE(QubitIndex, number_of_qubits,  round_num=j, save_figs=save_figs,
                                             system_config=system_config, all_expt_configs=expt_cfg, outerfolder=doc_folder)


            res_freqs, freq_pts, freq_center, amps, sys_config_rspec = res_spec.run()
            system_config['readout_cfg']['res_freq_ge'] = res_freqs

            # incorporating offset (if you don't want to, then set all values inside freq_offsets to zero)
            offset = freq_offsets[QubitIndex]
            offset_res_freqs = [r + offset for r in res_freqs]
            system_config['readout_cfg']['res_freq_ge'] = offset_res_freqs

            this_res_freq = offset_res_freqs[QubitIndex]
            res_freq_ge[QubitIndex] = float(this_res_freq)

            print('Qubit ', QubitIndex + 1, ' g-e res freq: ', this_res_freq)

            del res_spec

        ################################################### g-e Qubit spec ##################################################
        if run_flags["q_spec_ge"]:
            q_spec = QubitSpectroscopyMeasurementGE(QubitIndex, number_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,
                                         system_config=system_config, live_plot=live_plot, verbose = False, outerfolder=doc_folder, logger = None, qick_verbose = True,

                                         increase_reps = False, increase_reps_to = 500, all_expt_configs=expt_cfg)
            qspec_I, qspec_Q, qspec_freqs, sys_config_qspec, qspec_I_fit, qspec_Q_fit, qubit_freq, qubit_fit_err, qubit_fwhm = q_spec.run()

            qubit_freqs_ge[QubitIndex] = qubit_freq
            system_config['qubit_cfg']['qubit_freq_ge'][QubitIndex] = float(qubit_freq)
            print('Qubit ', QubitIndex + 1, ' g-e freq: ', float(qubit_freq))
            del q_spec

        ###################################################### g-e Rabi ####################################################
        # if run_flags["rabi_ge"]:
        #     rabi = AmplitudeRabiMeasurementGE(QubitIndex, number_of_qubits, doc_folder, j, signal, save_figs,
        #                                    system_config, live_plot,
        #                                    increase_qubit_reps, qubit_to_increase_reps_for, multiply_qubit_reps_by)
        #
        #     rabi_I, rabi_Q, rabi_gains, rabi_fit, pi_amp, sys_config_rabi = rabi.run()
        #
        #     system_config['qubit_cfg']['pi_amp'][QubitIndex] = float(pi_amp)
        #     print('Qubit ', QubitIndex + 1, ' g-e Pi Amp: ', float(pi_amp))
        #
        #     del rabi
        if run_flags["rabi_ge"]:
            try:
                rabi = AmplitudeRabiMeasurementGE(QubitIndex, number_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,save_shots=False,
                                               system_config = system_config, live_plot = live_plot,
                                               increase_qubit_reps = increase_qubit_reps,
                                               qubit_to_increase_reps_for = qubit_to_increase_reps_for,
                                               multiply_qubit_reps_by = multiply_qubit_reps_by,
                                               verbose = verbose, outerfolder=doc_folder, logger = rr_logger, unmasking_resgain = unmask, all_expt_configs=expt_cfg)
                (rabi_I, rabi_Q, rabi_gains, rabi_fit, pi_amp,
                 sys_config_rabi)  = rabi.run()


                # if these are None, fit didnt work
                if (rabi_fit is None and pi_amp is None):
                    rr_logger.info('g-e Rabi fit didnt work, skipping the rest of this qubit')
                    if verbose: print('g-e Rabi fit didnt work, skipping the rest of this qubit')
                    continue  # skip the rest of this qubit

                system_config['qubit_cfg']['pi_amp'][QubitIndex] = float(pi_amp)
                rr_logger.info(f'g-e Pi amplitude for qubit {QubitIndex + 1} is: {float(pi_amp)}')
                if verbose: print('g-e Pi amplitude for qubit ', QubitIndex + 1, ' is: ', float(pi_amp))
                del rabi

            except Exception as e:
                if debug_mode:
                    raise e # In debug mode, re-raise the exception immediately
                else:
                    rr_logger.exception(f'Got the following error, continuing: {e}')
                    if verbose: print(f'Got the following error, continuing: {e}')
                    continue #skip the rest of this qubit


        ################################################# e-f Res spec ####################################################
        if run_flags["res_spec_ef"]:
            res_specEF = ResonanceSpectroscopyMeasurementEF(QubitIndex, number_of_qubits,  round_num=j, save_figs=save_figs,
                                                 system_config = system_config, outerfolder=doc_folder, all_expt_configs=expt_cfg)

            res_freqs, freq_pts, freq_center, amps, sys_config_rspec_ef = res_specEF.run()
            system_config['readout_cfg']['res_freq_ef'] = res_freqs
            print('Qubit ', QubitIndex + 1, ' e-f res freq: ', res_freqs[QubitIndex])

            del res_specEF

        ################################################## e-f Qubit spec ##################################################
        if run_flags["q_spec_ef"]:
            # Qubit 4 needs more steps for e-f spec
            if QubitIndex == 3:
                increase_qubit_steps_ef = True  # if you want to increase the steps for a qubit, set to True

            ef_q_spec = QubitSpectroscopyMeasurementEF(QubitIndex, number_of_qubits, list_of_all_qubits,  round_num=j, save_figs=save_figs,
                                                 system_config = system_config, live_plot = live_plot, increase_qubit_reps=increase_qubit_steps_ef,
                                            qubit_to_increase_reps_for=increase_steps_to_ef, all_expt_configs=expt_cfg, outerfolder=doc_folder)
            efqspec_I, efqspec_Q, efqspec_freqs, efqspec_I_fit, efqspec_Q_fit, efqubit_freq, sys_config_qspec_ef = ef_q_spec.run()
            
            qubit_freqs_ef[QubitIndex] = efqubit_freq
            system_config['qubit_cfg']['qubit_freq_ef'][QubitIndex] = float(efqubit_freq)
            print('Qubit ', QubitIndex + 1, ' e-f Freq: ', float(efqubit_freq))

            del ef_q_spec

        ###################################################### e-f Rabi ####################################################
        # (self, qubit_index, number_of_qubits, expt_name=None, list_of_all_qubits=None, round_num=None,
        #                  signal=None, save_figs=None, system_config=None, live_plot=None,
        #                  increase_qubit_reps=None, qubit_to_increase_reps_for=None, multiply_qubit_reps_by=None, all_expt_configs = None,
        #                  qick_verbose=None, outerfolder=None, logger=None, verbose=None, unmasking_resgain = None, fit_data = None, exp_params={},
        #                  exp_config_entries_to_modify  = {}, sys_config_entries_to_modify  = {})
        if run_flags["rabi_ef"]:

            efrabi = AmplitudeRabiMeasurementEF(QubitIndex, number_of_qubits, list_of_all_qubits, round_num=j, signal=signal, save_figs=save_figs,
                                                system_config=system_config, live_plot=live_plot, fit_data=fit_data,
                                                increase_qubit_reps=increase_qubit_reps,
                                                qubit_to_increase_reps_for=qubit_to_increase_reps_for, multiply_qubit_reps_by=multiply_qubit_reps_by, all_expt_configs=expt_cfg, outerfolder=doc_folder)
            efrabi_I, efrabi_Q, efrabi_gains, efrabi_fit, efpi_amp, sys_config_rabi_ef = efrabi.run()



            system_config['qubit_cfg']['pi_ef_amp'][QubitIndex] = float(efpi_amp)
            print('Qubit ', QubitIndex + 1, ' e-f pulse amp: ', float(efpi_amp))

            del efrabi

        ###################################################### g-e T1 ####################################################
        if run_flags["t1_ge"]:
            t1_ge = T1Measurement(QubitIndex, number_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,
                                     system_config=system_config,
                                     live_plot=live_plot, fit_data=fit_data,
                                     increase_qubit_reps=increase_qubit_reps,
                                     qubit_to_increase_reps_for=qubit_to_increase_reps_for,
                                     multiply_qubit_reps_by=multiply_qubit_reps_by, all_expt_configs=expt_cfg, outerfolder=doc_folder)
           t1_est_ge, t1_err_ge, t1_I_ge, t1_Q_ge, t1_delay_times_ge, q1_fit_exponential_ge, sys_config_t1_ge = t1_ge.run()


            print('Qubit ', QubitIndex + 1, ' g-e T1: ', str(t1_est_ge))

            del t1_ge

        ###################################################### f-g T1 ####################################################
        if run_flags["t1_gf"]:
            t1_gf = T1Measurement(QubitIndex, number_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,
                               system_config=system_config,
                               live_plot=live_plot, fit_data=fit_data,
                               increase_qubit_reps=increase_qubit_reps,
                               qubit_to_increase_reps_for=qubit_to_increase_reps_for,
                               multiply_qubit_reps_by=multiply_qubit_reps_by, expt_name='T1_gf', all_expt_configs=expt_cfg, outerfolder=doc_folder)
            t1_est_gf, t1_err_gf, t1_I_gf, t1_Q_gf, t1_delay_times_gf, q1_fit_exponential_gf, sys_config_t1_gf = t1_gf.run()
            print('Qubit ', QubitIndex + 1, ' f-g T1: ', str(t1_est_gf))

            del t1_gf

        ###################################################### f-e T1 ####################################################
        if run_flags["t1_ef"]:
            t1_ef = T1Measurement(QubitIndex, number_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,
                                     system_config=system_config,
                                     live_plot=live_plot, fit_data=fit_data,
                                     increase_qubit_reps=increase_qubit_reps,
                                     qubit_to_increase_reps_for=qubit_to_increase_reps_for,
                                     multiply_qubit_reps_by=multiply_qubit_reps_by, expt_name='T1_ef', all_expt_configs=expt_cfg,  outerfolder=doc_folder)
            t1_I_ef, t1_Q_ef, t1_delay_times_ef , sys_config_t1_ef , t1_est_ef, t1_err_ef,  q1_fit_exponential_ef , efT1_Ishots, efT1_Qshots  = t1_ef.run()


            print('Qubit ', QubitIndex + 1, ' f-e T1: ', str(t1_est_ef))

            del t1_ef

        ################################################ FtoRes Spec #########################################################
        # This experiment is what Kester uses to transfer the f state to the resonator
        if run_flags["FtoRes_Spec"]:
            # system_config['qubit_cfg']['pi_ef_amp'][QubitIndex] = efrabis[QubitIndex]

            FtoResq_spec = QubitSpectroscopyMeasurementFtoRes(QubitIndex, number_of_qubits, list_of_all_qubits,  round_num=j, signal=signal, save_figs=signal,

                                                              system_config=system_config, live_plot=live_plot, all_expt_configs=expt_cfg , outerfolder=doc_folder)
            FtoResqspec_I, FtoResqspec_Q, FtoResqspec_freqs = FtoResq_spec.run()

            # FtoRes_fs[QubitIndex] =  FtoResqubit_freq
            # print('FtoResqubit_freq', FtoResqubit_freq)
            magFtoRes = np.sqrt(FtoResqspec_I ** 2 + FtoResqspec_Q ** 2)
            FtoResq_freq = FtoResqspec_freqs[np.argmin(magFtoRes)]
            system_config['qubit_cfg']['qubit_freq_ftores'][QubitIndex] = FtoResq_freq

        ########################################### g-e-f Single Shot Measurements ############################################
        if run_flags["ss_gef"]:

            ss = SingleShotMeasurementGEF(QubitIndex, number_of_qubits,   round_num=j, signal=signal, save_figs=signal,
                                      system_config=system_config, all_expt_configs=expt_cfg , outerfolder=doc_folder)
            iq_list_g, iq_list_e, iq_list_f, ig_new, qg_new, ie_new, qe_new, if_new, qf_new, theta_ge, threshold_ge, sys_config_ss_gef = ss.run()


            I_g = iq_list_g[QubitIndex][0].T[0]
            Q_g = iq_list_g[QubitIndex][0].T[1]
            I_e = iq_list_e[QubitIndex][0].T[0]
            Q_e = iq_list_e[QubitIndex][0].T[1]
            I_f = iq_list_f[QubitIndex][0].T[0]
            Q_f = iq_list_f[QubitIndex][0].T[1]

            if run_flags["ss_gef_fstate"]: # currently saves figs and h5 files every time this is run
                provided_sigma_num = None # de state circle radius = sigma_num * sigma. Set as None if you want the code to choose an appropriate one for you.
                Analysis = False # Keep as false, we are in RR mode here, not post-processing (analysis) mode
                RR = True # Keep as true, we are in RR mode here
                date_analysis = None # This only matters if you are in post-processing mode (for analysis purposes), keep as None here.
                round_num = j
                analysis_gef_SSF = GEF_SSF_ANALYSIS(doc_folder, QubitIndex, Analysis, RR, date_analysis, round_num)
                (line_point1, line_point2, center_e, radius_e, T, v, f_outside, line_point1_rot, line_point2_rot,
                 center_e_rot, radius_e_rot, T_rot, v_rot, f_outside_rot
                 ) = analysis_gef_SSF.fstate_analysis_plot(I_g, Q_g, I_e, Q_e, I_f, Q_f, ig_new, qg_new, ie_new, qe_new,
                                                           if_new, qf_new, theta_ge, threshold_ge, QubitIndex, provided_sigma_num)

        ############################################### Collect Results ################################################
        if save_data_h5:
            #---------------------Collect g-e Res Spec Results----------------
            if run_flags["res_spec_ge"]:
                res_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                res_data_ge[QubitIndex]['freq_pts'][j - batch_num * save_r - 1] = freq_pts
                res_data_ge[QubitIndex]['freq_center'][j - batch_num * save_r - 1] = freq_center
                res_data_ge[QubitIndex]['Amps'][j - batch_num * save_r - 1] = amps
                res_data_ge[QubitIndex]['Found Freqs'][j - batch_num * save_r - 1] = res_freqs
                res_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                res_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                res_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                res_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_rspec

            # ---------------------Collect e-f Res Spec Results----------------
            if run_flags["res_spec_ef"]:
                res_data_ef[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                res_data_ef[QubitIndex]['freq_pts'][j - batch_num * save_r - 1] = freq_pts
                res_data_ef[QubitIndex]['freq_center'][j - batch_num * save_r - 1] = freq_center
                res_data_ef[QubitIndex]['Amps'][j - batch_num * save_r - 1] = amps
                res_data_ef[QubitIndex]['Found Freqs'][j - batch_num * save_r - 1] = res_freqs
                res_data_ef[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                res_data_ef[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                res_data_ef[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                res_data_ef[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_rspec_ef

            # ---------------------Collect g-e QSpec Results----------------
            if run_flags["q_spec_ge"]:
                qspec_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                qspec_data_ge[QubitIndex]['I'][j - batch_num * save_r - 1] = qspec_I
                qspec_data_ge[QubitIndex]['Q'][j - batch_num * save_r - 1] = qspec_Q
                qspec_data_ge[QubitIndex]['Frequencies'][j - batch_num * save_r - 1] = qspec_freqs
                qspec_data_ge[QubitIndex]['I Fit'][j - batch_num * save_r - 1] = qspec_I_fit
                qspec_data_ge[QubitIndex]['Q Fit'][j - batch_num * save_r - 1] = qspec_Q_fit
                qspec_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                qspec_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                qspec_data_ge[QubitIndex]['Recycled QFreq'][j - batch_num * save_r - 1] = recycled_qfreq
                qspec_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                qspec_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_qspec
                qspec_data_ge[QubitIndex]['qubit_fit_error'][j - batch_num * save_r - 1] = qubit_fit_error
                qspec_data_ge[QubitIndex]['qubit_fwhm'][j - batch_num * save_r - 1] = qubit_fwhm

            # ---------------------Collect e-f QSpec Results----------------
            if run_flags["q_spec_ef"]:
                qspec_data_ef[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                qspec_data_ef[QubitIndex]['I'][j - batch_num * save_r - 1] = qspec_I
                qspec_data_ef[QubitIndex]['Q'][j - batch_num * save_r - 1] = qspec_Q
                qspec_data_ef[QubitIndex]['Frequencies'][j - batch_num * save_r - 1] = qspec_freqs
                qspec_data_ef[QubitIndex]['I Fit'][j - batch_num * save_r - 1] = qspec_I_fit
                qspec_data_ef[QubitIndex]['Q Fit'][j - batch_num * save_r - 1] = qspec_Q_fit
                qspec_data_ef[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                qspec_data_ef[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                # qspec_data_ef[QubitIndex]['Recycled QFreq'][j - batch_num * save_r - 1] = recycled_qfreq
                qspec_data_ef[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                qspec_data_ef[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_qspec_ef
                qspec_data_ge[QubitIndex]['ef_fit_error'][j - batch_num * save_r - 1] = ef_qubit_fit_error
                qspec_data_ge[QubitIndex]['ef_qubit_fwhm'][j - batch_num * save_r - 1] = ef_qubit_fwhm
                # ef_qubit_fit_err, ef_qubit_fwhm

            # ---------------------Collect g-e Rabi Results----------------
            if run_flags["rabi_ge"]:
                rabi_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                rabi_data_ge[QubitIndex]['I'][j - batch_num * save_r - 1] = rabi_I
                rabi_data_ge[QubitIndex]['Q'][j - batch_num * save_r - 1] = rabi_Q
                rabi_data_ge[QubitIndex]['Gains'][j - batch_num * save_r - 1] = rabi_gains
                rabi_data_ge[QubitIndex]['Fit'][j - batch_num * save_r - 1] = rabi_fit
                rabi_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                rabi_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                rabi_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                rabi_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_rabi
                rabi_data_ge[QubitIndex]['pi_amp'][j - batch_num * save_r - 1] = pi_amp
                rabi_data_ge[QubitIndex]['Ishots'][j - batch_num * save_r - 1] = Ishots
                rabi_data_ge[QubitIndex]['Qshots'][j - batch_num * save_r - 1] = Qshots

            # ---------------------Collect e-f Rabi Results----------------
            if run_flags["rabi_ef"]:
                rabi_data_ef[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                rabi_data_ef[QubitIndex]['I'][j - batch_num * save_r - 1] = rabi_I
                rabi_data_ef[QubitIndex]['Q'][j - batch_num * save_r - 1] = rabi_Q
                rabi_data_ef[QubitIndex]['Gains'][j - batch_num * save_r - 1] = rabi_gains
                rabi_data_ef[QubitIndex]['Fit'][j - batch_num * save_r - 1] = rabi_fit
                rabi_data_ef[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                rabi_data_ef[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                rabi_data_ef[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                rabi_data_ef[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_rabi_ef
                rabi_data_ef[QubitIndex]['efpi_amp'][j - batch_num * save_r - 1] = efpi_amp
                rabi_data_ef[QubitIndex]['efIshots'][j - batch_num * save_r - 1] = efIshots
                rabi_data_ef[QubitIndex]['efQshots'][j - batch_num * save_r - 1] = efQshots

            # ---------------------Collect g-e T1 Results----------------
            if run_flags["t1_ge"]:
                t1_data_ge[QubitIndex]['T1'][j - batch_num * save_r - 1] = t1_est_ge
                t1_data_ge[QubitIndex]['Errors'][j - batch_num * save_r - 1] = t1_err_ge
                t1_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                t1_data_ge[QubitIndex]['I'][j - batch_num * save_r - 1] = t1_I_ge
                t1_data_ge[QubitIndex]['Q'][j - batch_num * save_r - 1] = t1_Q_ge
                t1_data_ge[QubitIndex]['Delay Times'][j - batch_num * save_r - 1] = t1_delay_times_ge
                t1_data_ge[QubitIndex]['Fit'][j - batch_num * save_r - 1] = q1_fit_exponential_ge
                t1_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                t1_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                t1_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                t1_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_t1_ge
                t1_data_ge[QubitIndex]['T1_Ishots'][j - batch_num * save_r - 1] = T1_Ishots
                t1_data_ge[QubitIndex]['T1_Qshots'][j - batch_num * save_r - 1] = T1_Qshots

                # ---------------------Collect g-f T1 Results----------------
            if run_flags["t1_gf"]:
                t1_data_gf[QubitIndex]['T1'][j - batch_num * save_r - 1] = t1_est_gf
                t1_data_gf[QubitIndex]['Errors'][j - batch_num * save_r - 1] = t1_err_gf
                t1_data_gf[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                t1_data_gf[QubitIndex]['I'][j - batch_num * save_r - 1] = t1_I_gf
                t1_data_gf[QubitIndex]['Q'][j - batch_num * save_r - 1] = t1_Q_gf
                t1_data_gf[QubitIndex]['Delay Times'][j - batch_num * save_r - 1] = t1_delay_times_gf
                t1_data_gf[QubitIndex]['Fit'][j - batch_num * save_r - 1] = q1_fit_exponential_gf
                t1_data_gf[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                t1_data_gf[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                t1_data_gf[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                t1_data_gf[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_t1_gf
                t1_data_ge[QubitIndex]['T1_Ishots'][j - batch_num * save_r - 1] = gfT1_Ishots
                t1_data_ge[QubitIndex]['T1_Qshots'][j - batch_num * save_r - 1] = gfT1_Qshots

            # ---------------------Collect e-f T1 Results----------------
            if run_flags["t1_ef"]:
                t1_data_ef[QubitIndex]['T1'][j - batch_num * save_r - 1] = t1_est_ef
                t1_data_ef[QubitIndex]['Errors'][j - batch_num * save_r - 1] = t1_err_ef
                t1_data_ef[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                t1_data_ef[QubitIndex]['I'][j - batch_num * save_r - 1] = t1_I_ef
                t1_data_ef[QubitIndex]['Q'][j - batch_num * save_r - 1] = t1_Q_ef
                t1_data_ef[QubitIndex]['Delay Times'][j - batch_num * save_r - 1] = t1_delay_times_ef
                t1_data_ef[QubitIndex]['Fit'][j - batch_num * save_r - 1] = q1_fit_exponential_ef
                t1_data_ef[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                t1_data_ef[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                t1_data_ef[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                t1_data_ef[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_t1_ef
                t1_data_ge[QubitIndex]['T1_Ishots'][j - batch_num * save_r - 1] = efT1_Ishots
                t1_data_ge[QubitIndex]['T1_Qshots'][j - batch_num * save_r - 1] = efT1_Qshots

            # ---------------------Collect g-e-f Single Shot Results----------------
            if run_flags["ss_gef"]:
                # ss_data[QubitIndex]['Fidelity'][j - batch_num * save_r - 1] = fid
                ss_data_gef[QubitIndex]['Angle_ge'][j - batch_num * save_r - 1] = theta_ge
                ss_data_gef[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                    time.mktime(datetime.datetime.now().timetuple()))
                ss_data_gef[QubitIndex]['I_g'][j - batch_num * save_r - 1] = I_g
                ss_data_gef[QubitIndex]['Q_g'][j - batch_num * save_r - 1] = Q_g
                ss_data_gef[QubitIndex]['I_e'][j - batch_num * save_r - 1] = I_e
                ss_data_gef[QubitIndex]['Q_e'][j - batch_num * save_r - 1] = Q_e
                ss_data_gef[QubitIndex]['I_f'][j - batch_num * save_r - 1] = I_f
                ss_data_gef[QubitIndex]['Q_f'][j - batch_num * save_r - 1] = Q_f
                ss_data_gef[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                ss_data_gef[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                ss_data_gef[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                ss_data_gef[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_ss_gef

        del system_config

    ################################################## Potentially Save ################################################
    if save_data_h5:
        # Check if you are at the right round number
        # If so, then save all of the data and change the round num so you replace data starting next round
        if j % save_r == 0:
            batch_num += 1

            # --------------------------save ge res spec-----------------------
            if run_flags["res_spec_ge"]:
                save_to_h5(res_data_ge, data_folder, 'res_ge', batch_num, save_r)
                del res_data_ge

            # --------------------------save ef res spec-----------------------
            if run_flags["res_spec_ef"]:
                save_to_h5(res_data_ef, data_folder, 'res_ef', batch_num, save_r)
                del res_data_ef

            # --------------------------save ge qspec-----------------------
            if run_flags["q_spec_ge"]:
                save_to_h5(qspec_data_ge, data_folder, 'qspec_ge', batch_num, save_r)
                del qspec_data_ge

            # --------------------------save ef qspec-----------------------
            if run_flags["q_spec_ef"]:
                save_to_h5(qspec_data_ef, data_folder, 'qspec_ef', batch_num, save_r)
                del qspec_data_ef

            # -------------------------- save ge rabi -----------------------
            if run_flags["rabi_ge"]:
                save_to_h5(rabi_data_ge, data_folder, 'rabi_ge', batch_num, save_r)
                del rabi_data_ge

            # --------------------------save ef rabi-----------------------
            if run_flags["rabi_ef"]:
                save_to_h5(rabi_data_ef, data_folder, 'rabi_ef', batch_num, save_r)
                del rabi_data_ef

            # --------------------------save ge t1-----------------------
            if run_flags["t1_ge"]:
                save_to_h5(t1_data_ge, data_folder, 't1_ge', batch_num, save_r)
                del t1_data_ge

            # --------------------------save fg t1 -----------------------
            if run_flags["t1_gf"]:
                save_to_h5(t1_data_gf, data_folder, 't1_gf', batch_num, save_r)
                del t1_data_gf

            # --------------------------save ef t1 -----------------------
            if run_flags["t1_ef"]:
                save_to_h5(t1_data_ef, data_folder, 't1_ef', batch_num, save_r)
                del t1_data_ef

            # --------------------------save gef ss -----------------------
            if run_flags["ss_gef"]:
                save_to_h5(ss_data_gef, data_folder, 'ss_gef', batch_num, save_r)
                del ss_data_gef

            # reset all dictionaries to none for safety
            res_data_ge = create_data_dict(res_keys, save_r, list_of_all_qubits)
            res_data_ef = create_data_dict(res_keys_ef, save_r, list_of_all_qubits)

            qspec_data_ge = create_data_dict(qspec_keys, save_r, list_of_all_qubits)
            qspec_data_ef = create_data_dict(qspec_keys_ef, save_r, list_of_all_qubits)

            rabi_data_ge = create_data_dict(rabi_keys, save_r, list_of_all_qubits)
            rabi_data_ef = create_data_dict(rabi_keys_ef, save_r, list_of_all_qubits)

            t1_data_ge = create_data_dict(t1_keys, save_r, list_of_all_qubits)
            t1_data_gf = create_data_dict(t1_keys, save_r, list_of_all_qubits)
            t1_data_ef = create_data_dict(t1_keys, save_r, list_of_all_qubits)

            ss_data_gef = create_data_dict(ss_keys_gef, save_r, list_of_all_qubits)