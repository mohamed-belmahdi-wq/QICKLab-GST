import numpy as np
import matplotlib.pyplot as plt
import os

from qicklab.analysis import AnaRSpec, AnaQSpec, AnaT1, AnaSSF, AnaResStarkSpec, AnaStarkSpec, AnaAutoThreshold, AnaAmpRabi
from qicklab.utils import get_abs_min

############### set values here ###################
#study_dir = "/exp/cosmiq/data/QUIET/QICK_data/run6/6transmon/TLS_Comprehensive_Study/"
study_dir = "/Users/joycecs/PycharmProjects/PythonProject/.venv/QUIET/QUIET_data/RR_comprehensive_TLS"
#substudy = 'source_off_substudy1'
substudy = ''
data_dir = os.path.join(study_dir, substudy)
dataset = '2025-04-15_21-24-46'

QubitIndex = 0 #zero indexed
analysis_flags = {"get_threshold": True, "load_all_data": True, "stark_shift":True, "timestream": False, "round": False, "ssf_rounds": False}
selected_round = [10, 20, 30, 40, 50]
threshold = -920 #overwritten when get_threshold flag is set to True
theta = -2.27 #overwritten when get_threshold flag is set to True
sz=10 #fontsize for plots

res_stark_constant = [-17, 0, 0, 0, -25, 0] # from calibration resonator stark shift data
duffing_constant = [220, 1, 1, 1, 100, 1] # from calibration stark shift data, depends on detuning
anharmonicity = [-173.65, -177.3, -173.74, -171.45, -155.9, -165.9] #from run6 hamiltonian spreadsheet
detuning = [20, 10, 10, 10, 10, 10] #can be pulled from stark shift expt config
res_phase = [1.748, 0, 0, 0, 2.61, 0] #can be pulled from system config of optimization rspec or qspec (any measurement before SSF overwrites it)
ro_length = [211, 180, 180, 180, 180, 180] #Joyce will fill in correct value from QICK us2cycles conversion

verbose = False

if analysis_flags["get_threshold"]:
    print("Determining threshold...")

    ana_params = {
        "idx" : 0,
        "plot": True,
        "method": "from_ssf",
        "ssf_theta": None,
        "ssf_threshold": None,
        "res_phase": res_phase[QubitIndex],
        "ro_length": ro_length[QubitIndex],
    }

    if ana_params["method"] == "from_ssf":
        ## load ssf data from optimization. Pass data and result to the AnaAutoThreshold class
        print("Loading optimization SSF data...")

        ssf_ana_params = {
            "method": "gauss2",
        }

        opt_ssf_ge = AnaSSF(data_dir, dataset, QubitIndex, folder="optimization", ana_params=ssf_ana_params)
        ssf_data = opt_ssf_ge.load_all(verbose=verbose)
        ssf_result = opt_ssf_ge.run_analysis(verbose=verbose)
        ana_params["ssf_theta"] = ssf_result["thetas"][0]
        ana_params["ssf_threshold"] = ssf_result["thresholds"][0]

    auto = AnaAutoThreshold(data_dir, dataset, QubitIndex, ana_params=ana_params)

    data = auto.load_all()
    result = auto.run_analysis(verbose=verbose)
    #plt.show()

    theta = result["theta"]
    threshold = result["threshold"]

    auto.cleanup()
    del auto

if analysis_flags["load_all_data"]:

    try:
        print("Loading SSF data...")
        ssf_ana_params = {
            "method": "gauss2",
        }
        ssf_ge = AnaSSF(data_dir, dataset, QubitIndex, ana_params=ssf_ana_params)
        data = ssf_ge.load_all()
        result = ssf_ge.run_analysis()
        ssf_dates = data["dates"]
        ssf_n = data["n"]
        I_g = data["I_g"]
        Q_g = data["Q_g"]
        I_e = data["I_e"]
        Q_e  = data["Q_e"]
        thetas = result["thetas"]
        thresholds = result["thresholds"]
        fids =  result["fids"]
        start_time = ssf_dates[0]
    except Exception as e:
        print("ssf_ge data error or ssf_ge data missing in data-taking block")
        print(e)

    try:
        print("Loading detuning Stark spec data...")
        ana_params = {
            "theta": theta,
            "threshold": threshold,
            "anharmonicity": anharmonicity[QubitIndex],
            "detuning": detuning[QubitIndex],
            "duffing_constant": duffing_constant[QubitIndex],
            "thresholding": True,
        }
        stark = AnaStarkSpec(data_dir, dataset, QubitIndex, ana_params=ana_params)
        data = stark.load_all()
        result = stark.run_analysis()
        stark_dates = data["dates"]
        stark_n = data["n"]
        stark_gains = data["gain_sweep"]
        stark_steps = data["steps"]
        stark_reps = data["reps"]
        stark_I_shots = data["I"]
        stark_Q_shots = data["Q"]
        stark_P =  data["P"]
        stark_p_excited = result["p_excited"]
        stark_p_excited_subtract = result["p_excited_subtract"]
        stark_freqs = result["freqs"]
        stark_tls_freqs = result["TLS_freqs"]
    except Exception:
        raise
        print("qspec_ge data error or qspec_ge data missing in data-taking block")

if analysis_flags["stark_shift"]:
    fig, ax = plt.subplots(5, 1, constrained_layout=True)
    fig.suptitle(f'{substudy} dataset {dataset} qubit {QubitIndex + 1} stark shift spectroscopy')

    plot = ax[0]
    cbar = plt.colorbar(
        plot.pcolormesh(get_abs_min(start_time, stark_dates), stark_freqs, np.transpose(stark_p_excited),
                        shading="nearest", cmap="viridis"), ax=plot)
    cbar.set_label("P(MS=1)")
    plot.set_ylabel('stark shift [MHz]')
    plot.set_xlabel('time [min]')
    plot.set_title('raw data with thresholding from optimization SSF')

    plot = ax[1]
    cbar = plt.colorbar(
        plot.pcolormesh(get_abs_min(start_time, stark_dates), stark_freqs, np.transpose(stark_p_excited_subtract),
                        shading="nearest", cmap="viridis"), ax=plot)
    cbar.set_label("P(MS=1)")
    plot.set_ylabel('stark shift [MHz]')
    plot.set_xlabel('time [min]')
    plot.set_title('background subtraction')

    plot = ax[2]
    plot.plot(stark_freqs, stark_p_excited_subtract[70],linewidth=2)
    plot.scatter(stark_freqs[stark_tls_freqs[70]], stark_p_excited_subtract[70][stark_tls_freqs[70]],c='r')
    plot.set_ylabel('P(MS=1)')
    plot.set_xlabel('stark shift [MHz]')
    plot.set_title('TLS peak finding in round 70')

    plot = ax[3]
    abs_min = get_abs_min(start_time, stark_dates)
    cbar = plt.colorbar(plot.pcolormesh(abs_min, stark_freqs, np.transpose(stark_p_excited_subtract),
                        shading="nearest", cmap="viridis"), ax=plot)

    for round in np.arange(0, stark_n):
        if stark_tls_freqs[round] is not []:
            abs_min_repeat = np.ones(len(stark_tls_freqs[round])) * abs_min[round]
            plot.scatter(abs_min_repeat, stark_freqs[stark_tls_freqs[round]],c='r',marker='x',s=2)
    plot.set_ylabel('stark shift [MHz]')
    plot.set_xlabel('time [min]')
    plot.set_title('TLS peak finding in all rounds')

if analysis_flags["timestream"]:
    print("Generating timestream plots...")

    fig, ax = plt.subplots(5,1, layout='constrained')
    fig.suptitle(f'{substudy} dataset {dataset} qubit {QubitIndex + 1} timestream')


    ##### single-shot ##########
    plot = ax[0]
    try:
        plot.errorbar(get_abs_min(start_time, ssf_dates), np.array(fids) * 100, fmt='o')
        plot.set_xlabel('time [min]')
        plot.set_ylabel('single-shot fidelity [%]')
        for i in selected_round:
            plot.scatter((ssf_dates[i] - start_time).total_seconds() / 60, fids[i] * 100, marker="o", s=200, alpha=0.5)
    except Exception as e:
        raise e
        plot.set_title("ssf_ge data error")

    plot = ax[1]
    try:
        plot.plot(get_abs_min(start_time, ssf_dates), np.array(thetas), marker='o')
        plot.set_xlabel('time [min]')
        plot.set_ylabel('ssf angle [rad]')
    except Exception as e:
        raise e
        plot.set_title("ssf_ge data error")

    plot = ax[2]
    try:
        plot.plot(get_abs_min(start_time, ssf_dates), np.array(thresholds), marker='o')
        plot.set_xlabel('time [min]')
        plot.set_ylabel('threshold')
    except Exception as e:
        raise e
        plot.set_title("ssf_ge data error")

if analysis_flags["round"]:
    print("Generating individual round plots...")

    for round in selected_round:
        fig, ax = plt.subplots(2, 3, layout='constrained')
        fig.suptitle(f'{substudy} dataset {dataset} qubit {QubitIndex + 1} round {round}')
        # stark spec data #
        try:
            row = 0
            col = 1
            selected_steps = [0, 49, 99, 149, 199]
            for step_idx in selected_steps:
                ana_params = {
                    "idx" : round,
                    "step_idx" : step_idx,
                    "plot": False,
                }
                auto = AnaAutoThreshold(data_dir, dataset, QubitIndex, ana_params=ana_params)
                data = auto.load_sample()
                result = auto.run_analysis()
                I_shots = data["I"]
                Q_shots = data["Q"]
                theta = result["theta"]
                threshold = result["threshold"]
                i_new = result["i_new"]
                q_new = result["q_new"]
                state = (i_new < threshold)

                plot = ax[row][col]
                plot.scatter(i_new, q_new, marker="o", c=state)
                plot.plot([threshold, threshold],[np.min(q_new), np.max(q_new)],'k:')
                plot.set_xlabel("I [a.u.]")
                plot.set_ylabel("Q [a.u.]")
                plot.set_title(f"stark shift = {np.round(stark_freqs[step_idx],2)} MHz, theta = {np.round(theta, 3)}, threshold = {np.round(threshold, 2)}", fontsize=sz)
                plot.set_aspect("equal")
                col+=1
                if col > 2:
                    row = 1
                    col = 0

        except Exception as e:
            raise e
            plot.set_title("stark spec data error", fontsize=sz)

        plot = ax[0][0]
        try:
            theta0, threshold0, fid0, ig_new, qg_new, ie_new, qe_new, xg, yg, xe, ye = ssf_ge.get_round(round)
            plot.scatter(ig_new, qg_new, c='b', label='g', s=2)
            plot.scatter(ie_new, qe_new, c='r', label='e', s=2)
            plot.set_title(f'ssf_ge: fidelity = {np.round(fid0,3)*100}%, theta = {np.round(theta0, 3)}, threshold = {np.round(threshold0, 2)}', fontsize=sz)
            plot.scatter(xg, yg, c='k', s=6)
            plot.scatter(xe, ye, c='k', s=6)
            plot.set_xlabel('I [a.u.]', fontsize=sz)
            plot.set_ylabel('Q [a.u.]', fontsize=sz)
            plot.plot([threshold0, threshold0], [np.min(qe_new), np.max(qe_new)], 'k:', linewidth=2)
            plot.legend(fontsize=sz)
            plot.set_aspect("equal")
        except Exception:
            plot.set_title("ssf_ge data error", fontsize=sz)

if analysis_flags["ssf_rounds"]:
    print("Generating ssf rounds plots...")
    fig, ax = plt.subplots(2, len(selected_round), layout='constrained')
    fig.suptitle(f'{substudy} dataset {dataset} qubit {QubitIndex + 1}')

    idx = 0
    for round in selected_round:

            plot = ax[0][idx]
            theta0, threshold0, fid0, ig_new, qg_new, ie_new, qe_new, xg, yg, xe, ye = ssf_ge.get_round(round)
            plot.scatter(ig_new, qg_new, c='b', label='g', s=2)
            plot.scatter(ie_new, qe_new, c='r', label='e', s=2)
            plot.set_title(f'ssf_ge round {round} threshold = {np.round(threshold0, 2)}', fontsize=sz)
            plot.scatter(xg, yg, c='k', s=6)
            plot.scatter(xe, ye, c='k', s=6)
            plot.set_xlabel('I [a.u.]', fontsize=sz)
            plot.set_ylabel('Q [a.u.]', fontsize=sz)
            plot.plot([threshold0, threshold0], [np.min(qe_new), np.max(qe_new)], 'k:', linewidth=2)
            plot.legend(fontsize=sz)
            plot.set_aspect("equal")

            plot = ax[1][idx]
            xlims = [np.min(ig_new), np.max(ie_new)]
            ng, binsg, pg = plot.hist(ig_new, bins=100, range=xlims, color='b', label='g', alpha=0.5)
            ne, binse, pe = plot.hist(ie_new, bins=100, range=xlims, color='r', label='e', alpha=0.5)
            plot.plot([threshold0, threshold0], [0, np.max(ne) * 1.2], 'k:', linewidth=2)
            plot.set_xlabel('I [a.u.]', fontsize=sz)
            plot.set_title(f'ssf_ge: fidelity = {np.round(fid0, 2) * 100} %', fontsize=sz)

            idx = idx + 1


plt.show()