import os
import numpy as np
import datetime
import json, pathlib
import h5py
import time
import matplotlib.pyplot as plt
import copy
from qicklab import make_experiment_folders, create_data_dict, load_system_config, configure_logging, process_experiment_config, mask_gain_res, save_to_h5
from qicklab import (ResonanceSpectroscopyMeasurementGE, QubitSpectroscopyMeasurementGE, AmplitudeRabiMeasurementGE,
                    SingleShotMeasurementGE, ResGainFreqOffsetSweepGEMeasurement)

n = 1  # Number of rounds
signal = 'None'        #'I', or 'Q' depending on where the signal is (after optimization). Put 'None' if no optimization has happened
save_figs_RR = False   # save plots for RR measurements?
save_figs_opt = True # save plots for readout length sweep and 2D sweep results?
live_plot = False    # for live plotting open http://localhost:8097/ on firefox
fit_data = False # always set to False
unmask = True
FRIDGE = "QUIET"
list_of_all_qubits = [0, 1, 2, 3, 4, 5] # List of all qubits
Qs = [0] # List of qubits to measure
opt_lengths_from_len_sweep = [None] * 6 # creates list where the script will be storing the optimal readout lengths for each qubit. We currently have 6 qubits in total.
res_freq_ge = [None] * 6 # creates list where the script will be storing the freq of each resonator, to use in the 2d sweep

# --- For readout length sweep ----
n_loops = 4  # Number of repetitions per length to average
lengs = np.arange(3.5, 8.5, 0.5)
#----------------------------------

# For Nexus
# outerFolder = os.path.join("/home/nexusadmin/qick/NEXUS_sandbox/Data/Run30", str(datetime.date.today())) #change run number in each new run

# For Quiet
substudy = "qick_box_optimization"#unmasking_resgain"
outerFolder = os.path.join(f"/data/QICK_data/run7/6transmon/readout_optimization/{substudy}/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}/")

#Where to save the RR plots
outerfolder_plots_RR = outerFolder + "/documentation/"

# Where to save readout length sweep data
prefix = str(datetime.date.today())
output_folder_length = outerFolder + "/study_data/Data_h5/ge_readout_length_optimization/"
os.makedirs(output_folder_length, exist_ok=True)

# Where to save 2D sweep data
output_folder_2D = outerFolder + "/study_data/Data_h5/2D_GainFreq_Sweep/"
os.makedirs(output_folder_2D, exist_ok=True)

############################################## Optimization Flags #################################################
run_flags = {"RR_retuning": True, "readout_length_sweep": True, "2D_gain_freq_offset_sweep": True}

############################################## optimization outputs ##################################################
#Change for NEXUS vs QUIET
res_leng_vals = [7.0, 5.1, 5.1, 5.6, 5.6, 5.6] # all updated on 7/29/2025
res_gain = [0.8, 0.9, 0.95, 0.51, 0.61, 0.95] # all updated on 7/29/2025 except R5, we need to debug res spec for that resonator
freq_offsets = [0.1190, 0.0238, -0.1190, 0.2143, -0.0714, 0.0238] # # all updated on 7/29/2025 except R5, we need to debug res spec for that resonator

################################################## Expt config #####################################################
# Get the config from the json file, do a simple processing to reference the VNA values from the config and return that
expt_cfg_unprocessed = json.loads(pathlib.Path('../configs/QUIET/measurement_config.json').read_text())['expt_cfg']
expt_cfg = process_experiment_config(expt_cfg_unprocessed)
number_of_qubits = expt_cfg_unprocessed["tot_num_of_qubits"]

############################################ Readout Optimization Sweeps ###############################################
j=0 #round number, from RR code. Not really used here since we just run it once for each qubit

start=time.time()
for QubitIndex in Qs:
    # Get the config for this qubit
    system_config = load_system_config('Box', DAC_attenuator1=5,
                                       DAC_attenuator2=10, ADC_attenuator=10, config_dir='../../config/QUIET/',
                                       config_file='system_config.json')

    # Mask out all other resonators except this one
    res_gains = system_config.mask_gain_res(QubitIndex, IndexGain=res_gain[QubitIndex])
    system_config.readout_cfg['res_gain_ge'] = res_gains
    system_config.readout_cfg['res_length'] = res_leng_vals[QubitIndex]

    if run_flags["RR_retuning"]: # if you set this to False, it will use default params in the system config for res freq, qubit freq, and pi amp.
        ################################################## Res spec ####################################################

        res_spec = ResonanceSpectroscopyMeasurementGE(qubit_index = QubitIndex, number_of_qubits = number_of_qubits, expt_name = "res_spec", list_of_all_qubits = list_of_all_qubits,
                                            round_num = j, save_figs = save_figs_RR, system_config = system_config_fresh, all_expt_configs = expt_cfg, outerfolder = outerfolder_plots_RR, 
                                                unmasking_resgain = unmask)
        res_freqs, freq_pts, freq_center, amps, res_spec_config = res_spec.run()
        system_config.readout_cfg['res_freq_ge'] = res_freqs

        # incorporating offset (if you don't want to, then set all values inside freq_offsets to zero)
        offset = freq_offsets[QubitIndex]  # use optimized offset values
        offset_res_freqs = [r + offset for r in res_freqs]
        system_config.readout_cfg['res_freq_ge'] = offset_res_freqs

        # Used later when optimizing res gains and freqs, decide if you want to set the offsets to zero or not for the first round
        this_res_freq = offset_res_freqs[QubitIndex]
        res_freq_ge[QubitIndex] = float(this_res_freq)

        del res_spec

        ################################################## Qubit spec ##################################################

        q_spec = QubitSpectroscopyMeasurementGE(qubit_index = QubitIndex, number_of_qubits = number_of_qubits, expt_name = "qubit_spec_ge", list_of_all_qubits = list_of_all_qubits,
                                            round_num = j, save_figs = save_figs_RR, system_config = system_config_fresh, all_expt_configs = expt_cfg, outerfolder = outerfolder_plots_RR, 
                                                unmasking_resgain = unmask)
        qspec_I, qspec_Q, qspec_freqs, qspec_I_fit, qspec_Q_fit, qubit_freq, qspec_fwhm, qubit_freq_err, qubit_spec_config = q_spec.run()

        # if these are None, fit didnt work
        if (qspec_I_fit is None and qspec_Q_fit is None and qubit_freq is None):
            print('QSpec fit didnt work, skipping the rest of this qubit')
            continue  # skip the rest of this qubit

        system_config.qubit_cfg['qubit_freq_ge'][QubitIndex] = float(qubit_freq)
        print('Qubit freq for qubit ', QubitIndex + 1, ' is: ', float(qubit_freq))
        del q_spec

        ###################################################### Rabi ####################################################
        increase_qubit_reps = False  # if you want to increase the reps for a qubit, set to True
        qubit_to_increase_reps_for = 0  # only has impact if previous line is True
        multiply_qubit_reps_by = 2  # only has impact if the line two above is True
        print('ge Rabi')
        rabi = AmplitudeRabiMeasurementGE(qubit_index = QubitIndex, number_of_qubits = number_of_qubits, expt_name = "power_rabi_ge", list_of_all_qubits = list_of_all_qubits,
                                            round_num = j, save_figs = save_figs_RR, system_config = system_config_fresh, increase_qubit_reps = increase_qubit_reps,
                                          qubit_to_increase_reps_for = qubit_to_increase_reps_for, multiply_qubit_reps_by = multiply_qubit_reps_by,
                                            all_expt_configs = expt_cfg, outerfolder = outerfolder_plots_RR, unmasking_resgain = unmask)
        rabi_I, rabi_Q, rabi_gains, rabi_fit, pi_amp, sys_config_to_save = rabi.run()

        # if these are None, fit didnt work
        if (rabi_fit is None and pi_amp is None):
            print('Rabi fit didnt work, skipping the rest of this qubit')
            continue  # skip the rest of this qubit

        system_config.qubit_cfg['pi_amp'][QubitIndex] = float(pi_amp)
        print('Pi amplitude for qubit ', QubitIndex + 1, ' is: ', float(pi_amp))


    #MAKE DEEP COPY OF CONFIG, IMPORTANT!!!
    tuned_system_config = copy.deepcopy(system_config)

    # ------------------------------------Sweeping Readout Length----------------------------
    if run_flags["readout_length_sweep"]:
        QubitIndex = int(QubitIndex)  # Ensure QubitIndex is an integer

        avg_fids = []
        rms_fids = []

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        h5_filename = os.path.join(output_folder_length, f"ge_readoutlength_sweep_Q{QubitIndex + 1}_data_{timestamp}.h5")
        with h5py.File(h5_filename, 'w') as h5_file:
            # Top-level group for the qubit
            qubit_group = h5_file.create_group(f"Qubit_{QubitIndex + 1}")
            fids = []  # Store fidelity values for each loop
            ground_iq_data = []  # Store ground state IQ data for each loop
            excited_iq_data = []  # Store excited state IQ data for each loop

            # Iterate over each readout pulse length
            for leng in lengs:
                print(len)
                # Subgroup for each readout length within the round
                length_group = qubit_group.create_group(f"Length_{leng}")

                for k in range(n_loops):  # loops for each read out length
                    # ------------------------Single Shot-------------------------
                    # Initialize system_config for each loop iteration
                    system_config_fresh = copy.deepcopy(tuned_system_config)
                    # Set specific configuration values for each iteration
                    system_config_fresh.readout_cfg['res_length'] = leng  # Set the current readout pulse length

                    # Set gain for the current qubit
                    gain = res_gain[QubitIndex]
                    #res_gains = system_config_fresh.set_gain_filter_ge(QubitIndex, gain)  # Set gain for current qubit only
                    res_gains = system_config_fresh.mask_gain_res(QubitIndex, IndexGain=gain)
                    system_config_fresh.readout_cfg['res_gain_ge'] = res_gains

                    ss = SingleShotMeasurementGE(qubit_index = QubitIndex, number_of_qubits = number_of_qubits, expt_name = "Readout_Optimization", list_of_all_qubits = list_of_all_qubits,
                                                round_num = j, save_figs = save_figs_RR, system_config = system_config_fresh, all_expt_configs = expt_cfg, outerfolder = outerfolder_plots_RR,
                                                unmasking_resgain = unmask)
                    fid, angle, iq_list_g, iq_list_e, ss_config = ss.run()
                    print(ss_config)
                    fids.append(fid)

                    # Append IQ data for each loop
                    ground_iq_data.append(iq_list_g)
                    excited_iq_data.append(iq_list_e)

                    # Save individual fidelity and IQ data for this loop
                    loop_group = length_group.create_group(f"Loop_{k + 1}")
                    loop_group.create_dataset("fidelity", data=fid)
                    loop_group.create_dataset("ground_iq_data", data=iq_list_g)
                    loop_group.create_dataset("excited_iq_data", data=iq_list_e)

                    del system_config_fresh

                # Calculate average and RMS for fidelities across loops
                avg_fid = np.mean(fids)
                rms_fid = np.std(fids)
                avg_fids.append(avg_fid)
                rms_fids.append(rms_fid)

                # Calculate average IQ data across all loops
                avg_ground_iq = np.mean(ground_iq_data, axis=0)
                avg_excited_iq = np.mean(excited_iq_data, axis=0)

                fids.clear()
                ground_iq_data.clear()
                excited_iq_data.clear()

            # Save the averages and RMS to the HDF5 file for this length
            length_group.create_dataset("avg_fidelity", data=avg_fids)
            length_group.create_dataset("rms_fidelity", data=rms_fids)
            length_group.create_dataset("avg_ground_iq_data", data=avg_ground_iq)
            length_group.create_dataset("avg_excited_iq_data", data=avg_excited_iq)

        avg_max = max(avg_fids) # maximum readout fidelity
        avg_max_index = avg_fids.index(avg_max) # index of maximum readout fidelity
        max_len = lengs[avg_max_index] # readout length corresponding to the same index of the highest fidelity
        opt_lengths_from_len_sweep[QubitIndex] = max_len # saving best readout length for each qubit

        if save_figs_opt:
            # Plot the average fidelity vs. pulse length with error bars for each qubit
            plt.figure()
            plt.errorbar(lengs, avg_fids, yerr=rms_fids, fmt='-o', color='black')
            plt.axvline(x=max_len, linestyle="--", color="red")
            plt.text(max_len + 0.1, avg_fids[0], f'{max_len:.4f}', color='red')
            plt.xlabel('Readout and Pulse Length')
            plt.ylabel('Fidelity')
            plt.title(f'Avg Fidelity vs. Readout and Pulse Length for Qubit {QubitIndex + 1}, ({n_loops} repetitions)' , fontsize=10)
            os.makedirs(output_folder_length, exist_ok=True)
            file_nm = os.path.join(output_folder_length, f'ge_readoutlength_sweep_Q{QubitIndex + 1}_{timestamp}.png')
            plt.savefig(file_nm, dpi=300)
            print('res leng sweep plot saved to:', output_folder_length)
            plt.close()

        del avg_fids, rms_fids, avg_ground_iq, avg_excited_iq, loop_group, length_group

    # ---------------------------------Res Gain and Res Freq Sweeps------------------------------------------
    if run_flags["2D_gain_freq_offset_sweep"]:

        if run_flags["readout_length_sweep"]: # this means we let the script do both sweeps back to back (so we feed it results from 1D sweep automatically)
            optimal_lengths = opt_lengths_from_len_sweep
        else:
            optimal_lengths = res_leng_vals # this means we are doing the 2D sweep separately (so we feed it the readout lengths written here: res_leng_vals)

        date_str = str(datetime.date.today())
        output_folder = outerFolder + "/study_data/Data_h5/2D_Gain_Freq_Sweeps/"

        # Ensure the output folder exists
        os.makedirs(output_folder, exist_ok=True)

        # specify res_gain range you want to sweep, depending on each resonator's punchout thresholds
        if QubitIndex == 0 or QubitIndex == 1 or QubitIndex == 2 or QubitIndex == 5:
            gain_range = [0.8, 1.0]
        elif QubitIndex == 3 or QubitIndex == 4:
            gain_range = [0.46, 0.66]  # Gain range in a.u.

        # specify frequency range you will sweep over, using the resonator's frequency as the center frequency of the plot
        reference_frequency = res_freq_ge[QubitIndex]
        freq_range = [reference_frequency - 0.5, reference_frequency + 0.5] # Frequency range in MHz

        # Define number of steps (more steps = higher plot resolution)
        freq_steps = 21
        gain_steps = 4

        system_config_fresh = copy.deepcopy(tuned_system_config)

        print(f'Starting Qubit {QubitIndex + 1} res gain and res freq sweep.')
        sweep = ResGainFreqOffsetSweepMeasurementGE(qubit_index = QubitIndex, number_of_qubits = number_of_qubits, expt_name = "Readout_Optimization", list_of_all_qubits = list_of_all_qubits,
        round_num = j, save_figs = save_figs_RR, system_config = system_config_fresh, all_expt_configs = expt_cfg, outerfolder = outerfolder_plots_RR,
        unmasking_resgain = unmask)

        results = sweep.run(freq_range, gain_range, freq_steps, gain_steps, optimal_lengths)
        results = np.array(results)

        timestamp = time.strftime("%H%M%S")
        h5_file = os.path.join(output_folder, f"Gain_Freq_Sweep_Qubit_{QubitIndex + 1}_{timestamp}.h5")

        with h5py.File(h5_file, "w") as f:
            # Store the data
            f.create_dataset("results", data=results)
            # Store metadata
            f.attrs["gain_range"] = gain_range
            f.attrs["freq_range"] = freq_range
            f.attrs["reference_frequency"] = reference_frequency
            f.attrs["freq_steps"] = freq_steps
            f.attrs["gain_steps"] = gain_steps
            f.attrs["optimal_length"] = optimal_lengths[QubitIndex]

        if save_figs_opt:
            plt.imshow(results, aspect='auto',
                       extent=[gain_range[0], gain_range[1], freq_range[0] - reference_frequency,
                               freq_range[1] - reference_frequency],
                       origin='lower')
            plt.colorbar(label="Fidelity")
            plt.xlabel("Readout pulse gain (a.u.)")  # Gain on x-axis
            plt.ylabel("Readout frequency offset (MHz)")  # Frequency on y-axis
            plt.title(f"Gain-Frequency Sweep for Qubit {QubitIndex + 1}")
            os.makedirs(output_folder_2D, exist_ok=True)
            file_nm = os.path.join(output_folder_2D, f'ge_2Dsweep_resgain_freqoffset_Q{QubitIndex + 1}_{timestamp}.png')
            plt.savefig(file_nm, dpi=600, bbox_inches='tight')
            plt.close()
        del results, sweep

end=time.time()
print('timetaken=',end-start)