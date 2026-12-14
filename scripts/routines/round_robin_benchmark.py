import logging, datetime, json, pathlib,os
import numpy as np
import visdom
import time
import os
from qicklab import (ResonanceSpectroscopyMeasurementGE, TimeOfFlightMeasurement, SingleShotMeasurementGE, QubitSpectroscopyMeasurementGE, AmplitudeRabiMeasurementGE, T1Measurement,
                     T2RamseyMeasurementGE, T2EchoMeasurementGE)

from qicklab import (create_data_dict, make_experiment_folders, load_system_config, configure_logging, process_experiment_config, mask_gain_res, hist_ssf, save_to_h5)

################################################ Run Configurations ####################################################
st = time.time()
num_data_rounds = 1000000
pre_optimize = False
freq_offset_steps = 10
ssf_avgs_per_opt_pt = 5
save_r = 1                           # how many rounds to save after
signal = 'None'                      # 'I', or 'Q' depending on where the signal is (after optimization). Put 'None' if no optimization
save_figs = True                     # save plots for everything as you go along the RR script?
live_plot = False                     # for live plotting do "visdom" in comand line and then open http://localhost:8097/ on firefox
fit_data = True                     # fit the data here and save or plot the fits?
save_data_h5 = True                  # save all of the data to h5 files?
verbose = False                      # print everything to the console in real time, good for debugging, bad for memory
qick_verbose = True
rr_verbose = False                   # qick verbose prints the progress bar for each qick experiment as it is happening (the red bar that fills out as more experiment rounds/reps are being done)
debug_mode = False                   # if True, it disables the continuing function of RR if an error pops up in a class -- errors now stop the RR script
thresholding = False                 # use internal QICK threshold for ratio of Binary values on y for rabi/t1/t2r/t2e, or analog avg when false
increase_qubit_reps = False          # if you want to increase the reps for a qubit, set to True
unmask = True                          # Do you want to use the unmasking feature to increase resonator gain?
qubit_to_increase_reps_for = 0       # only has impact if previous line is True
multiply_qubit_reps_by = 2           # only has impact if the line two above is True
list_of_all_qubits = [0, 1, 2, 3, 4, 5] # All the available qubits
Qs_to_look_at = [0, 1, 2, 3, 4, 5]       # only list the qubits you want to do the RR for

qubit_freqs_ef = [None]*6
figure_quality = 200

# set which of the following you'd like to run to 'True'
run_flags = {"tof": False, "res_spec_ge": True, "q_spec_ge": False, "ss_ge": False, "rabi_ge":False, "t1_ge": False, "t2r_ge": False, "t2e_ge": False}

################################################ optimization outputs ###############################################
res_leng_vals = [5.0,5.5,5.5,6.0,6.0,6.0]
res_gain = [0.95,0.9,0.95,0.55,0.55,0.95]
freq_offsets = [-0.2143, 0, -0.16, -0.16, -0.16, -0.16]

################################################## Expt config #####################################################
# Get the config from the json file, do a simple processing to reference the VNA values from the config and return that
expt_cfg_unprocessed = json.loads(pathlib.Path('../configs/QUIET/measurement_config.json').read_text())['expt_cfg']
expt_cfg = process_experiment_config(expt_cfg_unprocessed)
tot_num_of_qubits = expt_cfg_unprocessed["tot_num_of_qubits"]

################################################ Data Saving Setup ##################################################
run_name = 'run7'
device_name = '6transmon'
substudy_txt_notes = ('Testing qicklab')
study = 'round_robin_benchmark'
sub_study = 'junkyard'
substudy_txt_notes = ('FH Spec Study. We will move the source about 50cm away from the fridge')#('Active Reset Test')##('round robin with relax delays of 1000us for T1 and T2 measurements.')#('Active Reset Test')#('Normal Round Robin during cooldown, now everything works properly, set debug to false to run

## Make the folder structure and save the notes
opt_folder, data_folder, doc_folder = make_experiment_folders(run_name, device_name, study, sub_study, substudy_txt_notes)
####################################################### RR #############################################################
log_file = os.path.join(doc_folder, "round_robin_script.log")
rr_logger = configure_logging(log_file)

# Define what to save to h5 files
res_keys = ['Dates', 'freq_pts', 'freq_center', 'Amps', 'Found Freqs', 'Round Num', 'Batch Num', 'Exp Config',
            'Syst Config']

qspec_keys = ['Dates', 'I', 'Q', 'Frequencies', 'I Fit', 'Q Fit', 'Round Num', 'Batch Num','Recycled QFreq',
              'Exp Config', 'Syst Config', 'fit_error', 'qubit_fwhm']

rabi_keys = ['Dates', 'I', 'Q', 'Gains', 'Fit', 'Round Num', 'Batch Num', 'Exp Config', 'Syst Config', 'pi_amp', 'Ishots', 'Qshots']
ss_keys = ['Fidelity', 'Angle', 'Dates', 'I_g', 'Q_g', 'I_e', 'Q_e', 'Round Num', 'Batch Num', 'Exp Config',
           'Syst Config']
# t1_I, t1_Q, t1_delay_times, sys_config_t1 , t1_est, t1_err,  q1_fit_exponential, T1_Ishots, T1_Qshots
t1_keys = ['T1', 'Errors', 'Dates', 'I', 'Q', 'Delay Times', 'Fit', 'Round Num', 'Batch Num', 'Exp Config',
           'Syst Config', 'T1_Ishots', 'T1_Qshots']
t2r_keys = ['T2', 'Errors', 'Dates', 'I', 'Q', 'Delay Times', 'Fit', 'Round Num', 'Batch Num', 'Exp Config',
            'Syst Config']
t2e_keys = ['T2E', 'Errors', 'Dates', 'I', 'Q', 'Delay Times', 'Fit', 'Round Num', 'Batch Num', 'Exp Config',
            'Syst Config']

#initialize a simple list to store the qspec values in incase a fit fails
stored_qspec_list = [None] * tot_num_of_qubits

if live_plot:
    # Check if visdom is connected right away, otherwise, throw an error
    if not (viz := visdom.Visdom()).check_connection(timeout_seconds=5):
        raise RuntimeError("Visdom server not connected!, Type \'visdom\' into the command line and go to "
                           "http://localhost:8097/ on firefox")

# initialize a dictionary to store those values
res_data_ge = create_data_dict(res_keys, save_r, list_of_all_qubits)
qspec_data_ge = create_data_dict(qspec_keys, save_r, list_of_all_qubits)
rabi_data_ge = create_data_dict(rabi_keys, save_r, list_of_all_qubits)
ss_data_ge = create_data_dict(ss_keys, save_r, list_of_all_qubits)
ef_ss_data_ge = create_data_dict(ss_keys, save_r, list_of_all_qubits)
t1_data_ge = create_data_dict(t1_keys, save_r, list_of_all_qubits)
t2r_data_ge = create_data_dict(t2r_keys, save_r, list_of_all_qubits)
t2e_data_ge = create_data_dict(t2e_keys, save_r, list_of_all_qubits)

## Initialize a simple list to store the qspec values in incase a fit fails
stored_qspec_list = [None] * tot_num_of_qubits
batch_num=0
j = 0
angles=[]
while j < num_data_rounds:
    j += 1
    for QubitIndex in Qs_to_look_at:
        recycled_qfreq = False

        #Get the config for this qubit
        system_config = load_system_config('Box', DAC_attenuator1 = 5,
                                           DAC_attenuator2 = 10, ADC_attenuator = 10, config_dir='../../config/QUIET/',
                                           config_file='system_config.json')

        #Mask out all other resonators except this one
        res_gains = mask_gain_res(QubitIndex, IndexGain=res_gain[QubitIndex], num_qubits=tot_num_of_qubits)
        system_config['readout_cfg']['res_gain_ge'] = res_gains
        system_config['readout_cfg']['res_length'] = res_leng_vals[QubitIndex]

        ###################################################### TOF #####################################################
        if run_flags["tof"]:
            tof = TimeOfFlightMeasurement(QubitIndex, doc_folder, system_config, j, save_figs)
            tof.run()
            del tof
        ################################################## Res spec ####################################################

        if run_flags["res_spec_ge"]:
            try:
                res_spec = ResonanceSpectroscopyMeasurementGE(QubitIndex, tot_num_of_qubits,   round_num=j, save_figs=save_figs,
                                                   system_config=system_config, verbose=rr_verbose, logger=rr_logger,
                                                   qick_verbose=qick_verbose, outerfolder=doc_folder, all_expt_configs=expt_cfg)
                res_freqs, freq_pts, freq_center, amps, sys_config_rspec = res_spec.run()
                system_config.readout_cfg['res_freq_ge'] = res_freqs
                offset = freq_offsets[QubitIndex]  # use optimized offset values
                offset_res_freqs = [r + offset for r in res_freqs]
                system_config.readout_cfg['res_freq_ge'] = offset_res_freqs
                del res_spec

            except Exception as e:
                if debug_mode:
                    raise e  # In debug mode, re-raise the exception immediately
                else:
                    rr_logger.exception(f'Got the following error, continuing: {e}')
                    if rr_verbose: print(f'Got the following error, continuing: {e}')
                    continue  # skip the rest of this qubit

            # ################### Roll Signal into I (need to configure for recent updates) ################################
            # #get the average theta value, then use that to rotate the signal. Plug that value into system_config res_phase
            # leng=4

            # ss = SingleShotMeasurementGE(QubitIndex, outerFolder, system_config, j, save_figs, expt_config=expt_cfg)
            # fid, angle, iq_list_g, iq_list_e = ss.run()
            # angles.append(angle)
            # #rr_logger.info(angles)
            # #rr_logger.info('avg theta: ', np.average(angles))
            # del ss

            ################################################## Qubit spec ##################################################

            if run_flags["q_spec_ge"]:
                try:
                    q_spec = QubitSpectroscopyMeasurementGE(QubitIndex, tot_num_of_qubits,  round_num=j,
                                                 signal=signal, save_figs=save_figs, system_config=system_config,
                                                 live_plot=live_plot, verbose=rr_verbose, outerfolder=doc_folder, logger=rr_logger, all_expt_configs=expt_cfg)
                    (qspec_I, qspec_Q, qspec_freqs, sys_config_qspec , qspec_I_fit,
                     qspec_Q_fit, qubit_freq, qubit_fit_err , qubit_fwhm) = q_spec.run()


                    if qspec_I_fit is None and qspec_Q_fit is None and qubit_freq is None:
                        if stored_qspec_list[QubitIndex] is not None:
                            system_config.qubit_cfg['qubit_freq_ge'][QubitIndex] = stored_qspec_list[QubitIndex]
                            rr_logger.warning(f"Using previous stored value: {stored_qspec_list[QubitIndex]}")
                            recycled_qfreq = True
                            qubit_freq = stored_qspec_list[QubitIndex]
                            system_config.qubit_cfg['qubit_freq_ge'][QubitIndex] = float(qubit_freq)
                            stored_qspec_list[QubitIndex] = float(qubit_freq)
                            if rr_verbose:
                                print(f"Using previous stored value: {qubit_freq}")
                        else:
                            rr_logger.warning(
                                f"No stored qubit spec value for qubit {QubitIndex}; skipping iteration.")
                            del q_spec

                            continue
                    else:
                        system_config.qubit_cfg['qubit_freq_ge'][QubitIndex] = float(qubit_freq)
                        stored_qspec_list[QubitIndex] = float(qubit_freq)
                    rr_logger.info(f"Qubit {QubitIndex + 1} frequency: {float(qubit_freq)}")
                    if rr_verbose:
                        print(f"Qubit {QubitIndex + 1} frequency: {float(qubit_freq)}")
                    del q_spec

                except Exception as e:
                    if debug_mode:
                        raise e
                    rr_logger.exception(f"RR QSpec error on qubit {QubitIndex}: {e}")
                    if rr_verbose:
                        print(f"RR QSpec error on qubit {QubitIndex}: {e}")
                    continue
            ########################################### Amplitude Rabi #################################################

            if run_flags["rabi_ge"]:
                try:
                    rabi = AmplitudeRabiMeasurementGE(QubitIndex, tot_num_of_qubits,  round_num=j, signal=signal,
                                           save_figs=save_figs,
                                           system_config=system_config, live_plot=live_plot,
                                           increase_qubit_reps=increase_qubit_reps,
                                           qubit_to_increase_reps_for=qubit_to_increase_reps_for,
                                           multiply_qubit_reps_by=multiply_qubit_reps_by,
                                           verbose=rr_verbose, outerfolder=doc_folder, logger=rr_logger, all_expt_configs=expt_cfg)
                     (rabi_I, rabi_Q, rabi_gains, rabi_fit, pi_amp, sys_config_rabi) = rabi.run()


                    # if these are None, fit didnt work
                    if (rabi_fit is None and pi_amp is None):
                        rr_logger.info('Rabi fit didnt work, skipping the rest of this qubit')
                        if rr_verbose: print('Rabi fit didnt work, skipping the rest of this qubit')
                        continue  # skip the rest of this qubit

                    system_config.qubit_cfg['pi_amp'][QubitIndex] = float(pi_amp)
                    rr_logger.info(f'Pi amplitude for qubit {QubitIndex + 1} is: {float(pi_amp)}')
                    if rr_verbose: print('Pi amplitude for qubit ', QubitIndex + 1, ' is: ', float(pi_amp))
                    del rabi

                except Exception as e:
                    if debug_mode:
                        raise e  # In debug mode, re-raise the exception immediately
                    else:
                        rr_logger.exception(f'Got the following error, continuing: {e}')
                        if rr_verbose: print(f'Got the following error, continuing: {e}')
                        continue  # skip the rest of this qubit

            # ################################################ Length Rabi  ############################################
            # from qicklab import LengthRabiMeasurement
            # len_rabi = LengthRabiMeasurement(Q, tot_num_of_qubits, '/data/QICK_data/run6/6transmon/test/', 0,
            #                                signal, save_figs=True, system_config=system_config,
            #                                live_plot=live_plot,
            #                                increase_qubit_reps=increase_qubit_reps,
            #                                qubit_to_increase_reps_for=qubit_to_increase_reps_for,
            #                                multiply_qubit_reps_by=multiply_qubit_reps_by,
            #                                verbose=verbose, logger=rr_logger,
            #                                qick_verbose=True, all_expt_configs=expt_cfg)
            # (rabi_I, rabi_Q, rabi_gains, rabi_fit, stored_pi_amp, sys_config_rabi) = len_rabi.run()

            ######################################### Single Shot Measurements #########################################

            if run_flags["ss_ge"]:
                try:
                    ss = SingleShotMeasurementGE(QubitIndex, tot_num_of_qubits,  round_num=j, save_figs=save_figs,
                                      system_config=system_config,
                                      verbose=rr_verbose, outerfolder=doc_folder, logger=rr_logger, all_expt_configs=expt_cfg)
                    fid, angle, iq_list_g, iq_list_e, sys_config_ss = ss.run()
                    I_g = iq_list_g[QubitIndex][0].T[0]
                    Q_g = iq_list_g[QubitIndex][0].T[1]
                    I_e = iq_list_e[QubitIndex][0].T[0]
                    Q_e = iq_list_e[QubitIndex][0].T[1]

                    fid, threshold, angle, ig_new, ie_new = hist_ssf(
                        data=[I_g, Q_g, I_e, Q_e], cfg=ss.config, plot=save_figs)

                except Exception as e:
                    if debug_mode:
                        raise  # In debug mode, re-raise the exception immediately
                    else:
                        rr_logger.exception(f'Got the following error, continuing: {e}')
                        if rr_verbose: print(f'Got the following error, continuing: {e}')
                        continue  # skip the rest of this qubit

            ###################################################### T1 ######################################################

            if run_flags["t1_ge"]:
                try:
                    t1 = T1Measurement(QubitIndex, tot_num_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,
                                       system_config=system_config,
                                       live_plot=live_plot, fit_data=fit_data,
                                       increase_qubit_reps=increase_qubit_reps,
                                       qubit_to_increase_reps_for=qubit_to_increase_reps_for,
                                       multiply_qubit_reps_by=multiply_qubit_reps_by,
                                       verbose=rr_verbose, outerfolder=doc_folder, logger=rr_logger, all_expt_configs=expt_cfg)
                    t1_est, t1_err, t1_I, t1_Q, t1_delay_times, q1_fit_exponential, sys_config_t1 = t1.run()

                    del t1

                except Exception as e:
                    if debug_mode:
                        raise e  # In debug mode, re-raise the exception immediately
                    else:
                        rr_logger.exception(f'Got the following error, continuing: {e}')
                        if rr_verbose: print(f'Got the following error, continuing: {e}')
                        continue  # skip the rest of this qubit

            ###################################################### T2R #####################################################

            if run_flags["t2r"]:
                try:
                    t2r = T2RamseyMeasurementGE(QubitIndex, tot_num_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,
                                                system_config=system_config, live_plot=live_plot, fit_data=fit_data,
                                                increase_qubit_reps=increase_qubit_reps,
                                                qubit_to_increase_reps_for=qubit_to_increase_reps_for,
                                                multiply_qubit_reps_by=multiply_qubit_reps_by,
                                                verbose=verbose, outerfolder=doc_folder, logger=rr_logger, all_expt_configs=expt_cfg)
                    t2r_est, t2r_err, t2r_I, t2r_Q, t2r_delay_times, fit_ramsey, sys_config_t2r = t2r.run()
                    del t2r

                except Exception as e:
                    if debug_mode:
                        raise e  # In debug mode, re-raise the exception immediately
                    else:
                        rr_logger.exception(f'Got the following error, continuing: {e}')
                        if verbose: print(f'Got the following error, continuing: {e}')
                        continue  # skip the rest of this qubit

            ##################################################### T2E ######################################################
            if run_flags["t2e"]:
                try:
                    t2e = T2EchoMeasurementGE(QubitIndex, tot_num_of_qubits,  round_num=j, signal=signal, save_figs=save_figs,
                                              system_config=system_config, live_plot=live_plot, fit_data=fit_data,
                                              increase_qubit_reps=increase_qubit_reps,
                                              qubit_to_increase_reps_for=qubit_to_increase_reps_for,
                                              multiply_qubit_reps_by=multiply_qubit_reps_by,
                                              verbose=verbose, outerfolder=doc_folder, logger=rr_logger, all_expt_configs=expt_cfg)
                    (t2e_est, t2e_err, t2e_I, t2e_Q, t2e_delay_times,
                     fit_t2e, sys_config_t2e) = t2e.run()
                    del t2e

                except Exception as e:
                    if debug_mode:
                        raise e  # In debug mode, re-raise the exception immediately
                    else:
                        rr_logger.exception(f'Got the following error, continuing: {e}')
                        if verbose: print(f'Got the following error, continuing: {e}')
                        continue  # skip the rest of this qubit

            ############################################### Collect Results ################################################
            if save_data_h5:
                # ---------------------Collect Res Spec Results----------------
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

                # ---------------------Collect QSpec Results----------------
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
                    qspec_data_ge[QubitIndex]['fit_error'][j - batch_num * save_r - 1] = qubit_fit_error
                    qspec_data_ge[QubitIndex]['qubit_fwhm'][j - batch_num * save_r - 1] = qubit_fwhm


                # ---------------------Collect Rabi Results----------------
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

                    # ---------------------Collect Single Shot Results----------------
                if run_flags["ss_ge"]:
                    ss_data_ge[QubitIndex]['Fidelity'][j - batch_num * save_r - 1] = fid
                    ss_data_ge[QubitIndex]['Angle'][j - batch_num * save_r - 1] = angle
                    ss_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                        time.mktime(datetime.datetime.now().timetuple()))
                    ss_data_ge[QubitIndex]['I_g'][j - batch_num * save_r - 1] = I_g
                    ss_data_ge[QubitIndex]['Q_g'][j - batch_num * save_r - 1] = Q_g
                    ss_data_ge[QubitIndex]['I_e'][j - batch_num * save_r - 1] = I_e
                    ss_data_ge[QubitIndex]['Q_e'][j - batch_num * save_r - 1] = Q_e
                    ss_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                    ss_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                    ss_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                    ss_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_ss

                # ---------------------Collect T1 Results----------------
                if run_flags["t1_ge"]:
                    t1_data_ge[QubitIndex]['T1'][j - batch_num * save_r - 1] = t1_est
                    t1_data_ge[QubitIndex]['Errors'][j - batch_num * save_r - 1] = t1_err
                    t1_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                        time.mktime(datetime.datetime.now().timetuple()))
                    t1_data_ge[QubitIndex]['I'][j - batch_num * save_r - 1] = t1_I
                    t1_data_ge[QubitIndex]['Q'][j - batch_num * save_r - 1] = t1_Q
                    t1_data_ge[QubitIndex]['Delay Times'][j - batch_num * save_r - 1] = t1_delay_times
                    t1_data_ge[QubitIndex]['Fit'][j - batch_num * save_r - 1] = q1_fit_exponential
                    t1_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                    t1_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                    t1_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                    t1_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_t1
                    t1_data_ge[QubitIndex]['T1_Ishots'][j - batch_num * save_r - 1] = T1_Ishots
                    t1_data_ge[QubitIndex]['T1_Qshots'][j - batch_num * save_r - 1] = T1_Qshots

                    # ---------------------Collect T2 Results----------------
                if run_flags["t2r_ge"]:
                    t2r_data_ge[QubitIndex]['T2'][j - batch_num * save_r - 1] = t2r_est
                    t2r_data_ge[QubitIndex]['Errors'][j - batch_num * save_r - 1] = t2r_err
                    t2r_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                        time.mktime(datetime.datetime.now().timetuple()))
                    t2r_data_ge[QubitIndex]['I'][j - batch_num * save_r - 1] = t2r_I
                    t2r_data_ge[QubitIndex]['Q'][j - batch_num * save_r - 1] = t2r_Q
                    t2r_data_ge[QubitIndex]['Delay Times'][j - batch_num * save_r - 1] = t2r_delay_times
                    t2r_data_ge[QubitIndex]['Fit'][j - batch_num * save_r - 1] = fit_ramsey
                    t2r_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                    t2r_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                    t2r_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                    t2r_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_t2r

                # ---------------------Collect T2E Results----------------
                if run_flags["t2e_ge"]:
                    t2e_data_ge[QubitIndex]['T2E'][j - batch_num * save_r - 1] = t2e_est
                    t2e_data_ge[QubitIndex]['Errors'][j - batch_num * save_r - 1] = t2e_err
                    t2e_data_ge[QubitIndex]['Dates'][j - batch_num * save_r - 1] = (
                        time.mktime(datetime.datetime.now().timetuple()))
                    t2e_data_ge[QubitIndex]['I'][j - batch_num * save_r - 1] = t2e_I
                    t2e_data_ge[QubitIndex]['Q'][j - batch_num * save_r - 1] = t2e_Q
                    t2e_data_ge[QubitIndex]['Delay Times'][j - batch_num * save_r - 1] = t2e_delay_times
                    t2e_data_ge[QubitIndex]['Fit'][j - batch_num * save_r - 1] = fit_t2e
                    t2e_data_ge[QubitIndex]['Round Num'][j - batch_num * save_r - 1] = j
                    t2e_data_ge[QubitIndex]['Batch Num'][j - batch_num * save_r - 1] = batch_num
                    t2e_data_ge[QubitIndex]['Exp Config'][j - batch_num * save_r - 1] = expt_cfg
                    t2e_data_ge[QubitIndex]['Syst Config'][j - batch_num * save_r - 1] = sys_config_t2e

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

                # --------------------------save ge qspec-----------------------
                if run_flags["q_spec_ge"]:
                    save_to_h5(qspec_data_ge, data_folder, 'qspec_ge', batch_num, save_r)
                    del qspec_data_ge

                # -------------------------- save ge rabi -----------------------
                if run_flags["rabi_ge"]:
                    save_to_h5(rabi_data_ge, data_folder, 'rabi_ge', batch_num, save_r)
                    del rabi_data_ge

                # --------------------------save ge ss -----------------------
                if run_flags["ss_ge"]:
                    save_to_h5(ss_data_ge, data_folder, 'ss_ge', batch_num, save_r)
                    del ss_data_ge

                # --------------------------save ge t1-----------------------
                if run_flags["t1_ge"]:
                    save_to_h5(t1_data_ge, data_folder, 't1_ge', batch_num, save_r)
                    del t1_data_ge

                # --------------------------save ge t2r-----------------------
                if run_flags["t2r_ge"]:
                    save_to_h5(t2r_data_ge, data_folder, 't2_ge', batch_num, save_r)
                    del t2r_data_ge

                # --------------------------save ge t2e-----------------------
                if run_flags["t2e_ge"]:
                    save_to_h5(t2e_data_ge, data_folder, 't2e_ge', batch_num, save_r)
                    del t2e_data_ge

                # reset all dictionaries to none for safety
                res_data_ge = create_data_dict(res_keys, save_r, list_of_all_qubits)
                qspec_data_ge = create_data_dict(qspec_keys, save_r, list_of_all_qubits)
                rabi_data_ge = create_data_dict(rabi_keys, save_r, list_of_all_qubits)
                ss_data_ge = create_data_dict(ss_keys, save_r, list_of_all_qubits)
                t1_data_ge = create_data_dict(t1_keys, save_r, list_of_all_qubits)
                t2r_data_ge = create_data_dict(t2r_keys, save_r, list_of_all_qubits)
                t2e_data_ge = create_data_dict(t2e_keys, save_r, list_of_all_qubits)
