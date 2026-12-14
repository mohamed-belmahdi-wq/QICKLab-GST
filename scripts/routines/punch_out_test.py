import sys
import os
import datetime, json, pathlib
from qicklab import process_experiment_config, load_system_config
sys.path.append(os.path.abspath("/home/qubituser/Documents/GitHub/tprocv2_demos/qick_tprocv2_experiments_mux/")) # for QUIET
# sys.path.append(os.path.abspath("/home/nexusadmin/Documents/GitHub/tprocv2_demos/qick_tprocv2_experiments_mux_nexus/")) # for NEXUS
from qicklab.experiments.PunchoutMeasurement import PunchoutMeasurement

## Get the config from the json file, do a simple processing to reference the VNA values from the config and return that
expt_cfg_unprocessed = json.loads(pathlib.Path('../configs/QUIET/measurement_config.json').read_text())['expt_cfg']
expt_cfg = process_experiment_config(expt_cfg_unprocessed)

number_of_qubits = 6  #currently 4 for NEXUS, 6 for QUIET

substudy = 'junkyard'
outerFolder = os.path.join(f"/data/QICK_data/run7/6transmon/readout_optimization/{substudy}/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}/")
outerfolder_plots = outerFolder + "/documentation/"

DAC_att_1 = 10
DAC_att_2 = 15
DAC_att = DAC_att_1 + DAC_att_2
ADC_att = 17

system_config = load_system_config('Box', DAC_attenuator1=DAC_att_1,
                                   DAC_attenuator2=DAC_att_2, ADC_attenuator=ADC_att, config_dir='../../config/QUIET/',
                                   config_file='system_config.json')
Qubit_index= 0 #starts at 0
Unmask = True

punch_out   = PunchoutMeasurement(Qubit_index, number_of_qubits, system_config=system_config , outerfolder=outerfolder_plots, Unmask=Unmask, all_expt_configs=expt_cfg)

start_gain, stop_gain, num_points =  0.1, 1, 5 # for QUIET
#start_gain, stop_gain, num_points = 0.0, 0.8, 10 # for NEXUS

punch_out.run(system_config['soccfg'], system_config['soc'], start_gain, stop_gain, num_points, DAC_att, ADC_att, plot_Center_shift = True, plot_ressweeps = True)

del punch_out
del system_config