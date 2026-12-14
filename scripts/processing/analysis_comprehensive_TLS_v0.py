import numpy as np
import matplotlib.pyplot as plt
import os

from qicklab.analysis import AnaQSpec, AnaT1, AnaSSF, AnaResStarkSpec, AnaStarkSpec, AnaAutoThreshold, AnaAmpRabi, AnaRSpec
from qicklab.utils import get_abs_min

np.random.seed(1001)
############### set values here ###################
study_dir = "/exp/cosmiq/data/QUIET/QICK_data/run6/6transmon/TLS_Comprehensive_Study"

substudy = 'source_off_substudy1'
data_dir = os.path.join(study_dir, substudy)
dataset = '2025-04-15_21-24-46'

QubitIndex = 0 #zero indexed
analysis_flags = {"get_threshold": True, "load_all_data": True, "load_optimization_data": True, "timestream": True, "round": True, "g-e_optimization_report": True}
selected_round = [73]
threshold = 0 #overwritten when get_threshold flag is set to True
theta = 0 #overwritten when get_threshold flag is set to True
sz=10 #fontsize for plots

############### experimental constants ###############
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
    plt.show()

    theta = result["theta"]
    threshold = result["threshold"]

    auto.cleanup()
    del auto

if analysis_flags["load_all_data"]:
    
    ## =============================== QSPEC =============================== ##
    print("Loading qspec data...")

    ana_params = {
        "plot_idxs": [],#selected_round,
    }

    qspec_ge = AnaQSpec(data_dir, dataset, QubitIndex, ana_params=ana_params)
    
    data = qspec_ge.load_all(verbose=verbose)
    result = qspec_ge.run_analysis(verbose=verbose)

    start_time = data["dates"][0]
    qspec_dates = data["dates"]
    qspec_probe_freqs = data["probe_freqs"]
    qspec_I = data["I"]
    qspec_Q = data["Q"]
    qspec_n = data["n"]
    qspec_mag = np.sqrt(np.square(qspec_I)+np.square(qspec_Q))

    qspec_freqs = result["freqs"]
    qspec_errs = result["errs"]
    qspec_fwhms = result["fwhms"]

    # qspec_ge.cleanup()

    ## =============================== SSF =============================== ##
    print("Loading SSF data...")

    ana_params = {
        "method": "gauss2",
    }

    ssf_ge = AnaSSF(data_dir, dataset, QubitIndex, ana_params=ana_params)
    data = ssf_ge.load_all(verbose=verbose)
    result = ssf_ge.run_analysis(verbose=verbose)

    ssf_dates = data["dates"]
    ssf_n = data["n"]
    I_g = data["I_g"]
    Q_g = data["Q_g"]
    I_e = data["I_e"]
    Q_e = data["Q_e"]
    fids = result["fids"]
    # angles = result["thetas"]
    # thresholds = result["thresholds"]

    # ssf_ge.cleanup()

    ## =============================== T1 =============================== ##
    print("Loading T1 data...")

    ana_params = {
        "theta": theta,
        "threshold": threshold,
        "thresholding": True
    }

    t1_ge = AnaT1(data_dir, dataset, QubitIndex, ana_params=ana_params)
    data = t1_ge.load_all(verbose=verbose)
    result = t1_ge.run_analysis(verbose=verbose)

    t1_dates = data["dates"]
    delay_times = data["delay_times"]
    t1_n = data["n"]
    t1_p_excited = result["p_excited"]
    t1s = result["t1s"]
    t1_errs = result["t1_errs"]

    # t1_ge.cleanup()

    ## =============================== HG QSPEC =============================== ##
    print("Loading HGqspec data...")

    hgqspec = AnaQSpec(data_dir, dataset, QubitIndex, expt_name="high_gain_qspec_ge", ana_params={})
    
    data = hgqspec.load_all(verbose=verbose)
    result = hgqspec.run_analysis(verbose=verbose)

    hgqspec_dates = data["dates"]
    hgqspec_probe_freqs = data["probe_freqs"]
    hgqspec_I = data["I"]
    hgqspec_Q = data["Q"]
    hgqspec_mag = np.sqrt(np.square(hgqspec_I) + np.square(hgqspec_Q))

    # hgqspec.cleanup()

    ## =============================== ResStark Spec =============================== ##
    print("Loading resonator Stark spec data...")
    ana_params = {
        "theta": theta,
        "threshold": threshold,
        "stark_constant": res_stark_constant[QubitIndex],
        "thresholding": True
    }

    rstark = AnaResStarkSpec(data_dir, dataset, QubitIndex, ana_params=ana_params)

    data = rstark.load_all(verbose=verbose)
    result = rstark.run_analysis(verbose=verbose)

    rstark_dates = data["dates"]
    rstark_n = data["n"]
    rstark_gains = data["gain_sweep"]
    rstark_p_excited = result["p_excited"]
    rstark_freqs = result["freqs"]

    # rstark.cleanup()
    
    ## =============================== Stark Spec =============================== ##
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
    data = stark.load_all(verbose=verbose)
    result = stark.run_analysis(verbose=verbose)

    stark_dates = data["dates"]
    stark_n = data["n"]
    stark_gains = data["gain_sweep"]
    stark_p_excited = result["p_excited"]
    stark_freqs = result["freqs"]

    # stark.cleanup()

if analysis_flags["load_optimization_data"]:
    try:
        print("loading optimization rspec g-e data... ")
        rspec_ge = AnaRSpec(data_dir, dataset, QubitIndex, folder="optimization")
        data = rspec_ge.load_all(verbose=verbose)
        result = rspec_ge.run_analysis(verbose=verbose)
        rspec_dates = data["dates"]
        rspec_n = data["n"]
        rspec_probe_freqs = data["probe_freqs"]
        rspec_mags = data["mags"]
        rspec_freqs =  data["freqs"]
        rspec_freq_centers =  data["freq_centers"]
        start_opt_rspec = rspec_dates[0]
    except Exception as e:
        print(e)
        print("rspec_ge data error or rspec_ge data missing in optimization block")

    try:
        print("Loading optimization g-e qspec data...")
        opt_qspec_ge = AnaQSpec(data_dir, dataset, QubitIndex, folder="optimization")
        data = opt_qspec_ge.load_all(verbose=verbose)
        result = opt_qspec_ge.run_analysis(verbose=verbose)
        opt_qspec_dates = data["dates"]
        opt_qspec_n = data["n"]
        opt_qspec_probe_freqs = data["probe_freqs"]
        opt_qspec_I = data["I"]
        opt_qspec_Q = data["Q"]
        opt_qspec_freqs = result["freqs"]
        opt_qspec_errs = result["errs"]
        opt_qspec_fwhms = result["fwhms"]
        start_opt_qspec = opt_qspec_dates[0]
    except Exception as e:
        print(e)
        print("qspec_ge data error or qspec_ge data missing in optimization block")

    try:
        print("Loading optimization T1 data...")
        ana_params = {
            "theta": theta,
            "threshold": threshold,
        }
        opt_t1_ge = AnaT1(data_dir, dataset, QubitIndex, folder="optimization", expt_name="t1_ge_long_relax", ana_params=ana_params)
        data = opt_t1_ge.load_all(verbose=verbose)
        result = opt_t1_ge.run_analysis(verbose=verbose)
        opt_t1_dates = data["dates"]
        opt_t1_n = data["n"]
        opt_delay_times = data["delay_times"]
        opt_t1_steps = data["steps"]
        opt_t1_reps = data["reps"]
        opt_t1_I_shots = data["I"]
        opt_t1_Q_shots = data["Q"]
        opt_t1_p_excited = result["p_excited"]
    except Exception as e:
        print(e)
        print("t1_ge data error or t1_ge data missing in optimization block")

    try:
        print("Loading optimization amp_rabi_ge data...")
        amp_rabi_ge = AnaAmpRabi(data_dir, dataset, QubitIndex, folder="optimization")
        data = amp_rabi_ge.load_all(verbose=verbose)
        result = amp_rabi_ge.run_analysis(verbose=verbose)
        rabi_dates = data["dates"]
        rabi_n = data["n"]
        rabi_gains = data["gains"]
        rabi_I = data["I"]
        rabi_Q = data["Q"]
        pi_amps = result["pi_amps"]
    except Exception as e:
        print(e)
        print("amp_rabi_ge data error or amp_rabi_ge data missing in optimization block")

    try:
        print("Loading optimization SSF data...")
        ana_params = {
            "method": "gauss2",
        }
        opt_ssf_ge = AnaSSF(data_dir, dataset, QubitIndex, folder="optimization", ana_params=ana_params)
        data = opt_ssf_ge.load_all(verbose=verbose)
        result = opt_ssf_ge.run_analysis(verbose=verbose)
        opt_ssf_dates = data["dates"]
        opt_ssf_n = data["n"]
        opt_I_g = data["I_g"]
        opt_Q_g = data["Q_g"]
        opt_I_e = data["I_e"]
        opt_Q_e = data["Q_e"]
        opt_thetas = result["thetas"]
        opt_thresholds = result["thresholds"]
        opt_fids = result["fids"]
    except Exception as e:
        print(e)
        print("ssf_ge data error or ssf_ge data missing in optimization block")

if analysis_flags["timestream"]:
    print("Generating timestream plots...")

    fig, ax = plt.subplots(3,2, layout='constrained')
    fig.suptitle(f'{substudy} dataset {dataset} qubit {QubitIndex + 1} timestream')

    #### low gain qspec ####
    plot = ax[0][0]
    try:
        plot.errorbar(get_abs_min(start_time,qspec_dates), qspec_freqs, qspec_errs, fmt='o')
        plot.set_xlabel('time [min]')
        plot.set_ylabel('qspec frequency [MHz]')
        for i in selected_round:
            plot.scatter((qspec_dates[i] - start_time).total_seconds()/60, qspec_freqs[i], marker="o",s=200, alpha=0.5)
    except Exception:
        plot.title("qspec_ge data error")

    ##### single-shot ##########
    plot = ax[1][0]
    try:
        plot.errorbar(get_abs_min(start_time,ssf_dates), np.array(fids) * 100, fmt='o')
        plot.set_xlabel('time [min]')
        plot.set_ylabel('single-shot fidelity [%]')
        for i in selected_round:
            plot.scatter((ssf_dates[i] - start_time).total_seconds()/60, fids[i]*100, marker="o",s=200, alpha=0.5)
    except Exception:
        plot.set_title("ssf_ge data error")

    ##### t1 data #####
    plot = ax[2][0]
    try:
        plot.errorbar(get_abs_min(start_time,t1_dates), t1s, t1_errs, fmt='o')
        plot.set_xlabel('time [min]')
        plot.set_ylabel('t1_ge [us]')
        for i in selected_round:
            plot.scatter((t1_dates[i] - start_time).total_seconds()/60, t1s[i], marker="o",s=200, alpha=0.5)
    except Exception:
        plot.title("t1_ge data error")

    ## low gain qspec color plot ##
    plot = ax[0][1]
    try:
        cbar = plt.colorbar(plot.pcolormesh(get_abs_min(np.min(qspec_dates), qspec_dates), qspec_probe_freqs, np.transpose(qspec_mag),
                        shading="nearest", cmap="viridis"), ax=plot)
        cbar.set_label("I,Q magnitude [a.u.]")
        plot.set_ylabel('qubit probe frequency [MHz]')
        plot.set_xlabel('time [min]')
        plot.set_title('qspec_ge')
        for i in selected_round:
            plot.scatter((qspec_dates[i] - start_time).total_seconds() / 60, qspec_probe_freqs[0], marker="^",
                         s=200, alpha=1.0)
    except Exception:
        plot.title("qspec_ge data error")

    ##### high gain qspec #####
    plot = ax[1][1]
    try:
        cbar = plt.colorbar(plot.pcolormesh(get_abs_min(start_time,hgqspec_dates), hgqspec_probe_freqs , np.transpose(hgqspec_mag),
                                        shading="nearest", cmap="viridis"), ax=plot)
        cbar.set_label("I,Q magnitude [a.u.]")
        plot.set_ylabel('qubit probe frequency [MHz]')
        plot.set_xlabel('time [min]')
        plot.set_title('high gain qspec_ge')
        for i in selected_round:
            plot.scatter((hgqspec_dates[i] - start_time).total_seconds()/60, hgqspec_probe_freqs[0], marker="^",s=200, alpha=1.0)
    except Exception:
        plot.title("high gain qspec_ge data error")

    # ##### res stark spec ######
    # plot = ax[1][1]
    # try:
    #     cbar = plt.colorbar(plot.pcolormesh(get_abs_min(start_time,rstark_dates), rstark_freqs, np.transpose(rstark_p_excited),
    #                                     shading="nearest", cmap="viridis"), ax=plot)
    #     cbar.set_label("P(MS=1)")
    #     plot.set_ylabel('stark shift [MHz]')
    #     plot.set_xlabel('time [min]')
    #     plot.set_title('stark tone @ resonator frequency')
    #     for i in selected_round:
    #         plot.scatter((rstark_dates[i] - start_time).total_seconds()/60, rstark_freqs[len(rstark_freqs)-1], marker="^",s=150, alpha=1.0)
    # except Exception:
    #     plot.title("res stark spec data error")

    #### stark spec at fixed detuning #####
    plot = ax[2][1]
    try:
        cbar = plt.colorbar(plot.pcolormesh(get_abs_min(start_time,stark_dates), stark_freqs, np.transpose(stark_p_excited),
                                        shading="nearest", cmap="viridis"), ax=plot)
        cbar.set_label("P(MS=1)")
        plot.set_ylabel('stark shift [MHz]')
        plot.set_xlabel('time [min]')
        plot.set_title('stark tone @ fixed detuning from qubit frequency')
        for i in selected_round:
            plot.scatter((stark_dates[i] - start_time).total_seconds()/60, stark_freqs[len(stark_freqs)-1], marker="^",s=150, alpha=1.0)
    except Exception:
        plot.title("stark spec data error")

    #plt.show(block=False)

if analysis_flags['round']:
    print("Generating round-robin plots...")
    fig, ax = plt.subplots(2, 3, layout='constrained')
    plt.rcParams['lines.linewidth'] = 1

    for round in selected_round:
        ##### qspec data ####
        qfreq, qfreq_err, fwhm, qspec_fit = qspec_ge.get_round(round, plot=False)
        plot = ax[0][0]
        try:
            plot.plot(qspec_probe_freqs, qspec_mag[round], label=f'round {round + 1}')
            plot.plot(qspec_probe_freqs, qspec_fit, 'k:')
            plot.set_xlabel('qubit probe frequency [MHz]',fontsize=sz)
            plot.set_ylabel('I,Q magnitude [a.u.]',fontsize=sz)
            plot.set_title('low gain qspec_ge',fontsize=sz)
            plot.legend()
        except Exception:
            plot.set_title("qspec_ge data error",fontsize=sz)


        ##### high gain qspec #####
        plot = ax[0][1]
        try:
            plot.plot(hgqspec_probe_freqs, hgqspec_mag[round], label=f'round {round + 1}')
            plot.legend()
            plot.set_xlabel('qubit probe frequency [MHz]',fontsize=sz)
            plot.set_ylabel('I,Q magnitude [a.u.]',fontsize=sz)
            plot.set_title('high gain qspec_ge',fontsize=sz)
        except Exception:
            plot.set_title("high gain qspec_ge data error",fontsize=sz)

        ##### t1 data #####
        q1_fit_exponential, T1_err, T1_est = t1_ge.get_round(round, plot=False)
        plot = ax[0][2]

        try:
            plot.plot(delay_times, t1_p_excited[round], label=f'round {round + 1} T1 = {T1_est:.2f} +/- {T1_err:.2f} us')
            plot.plot(delay_times, q1_fit_exponential, 'k:')
            plot.set_title('t1_ge',fontsize=sz)
            plot.set_ylabel('P(e)',fontsize=sz)
            plot.set_xlabel('delay time [us]',fontsize=sz)
            plot.legend(fontsize=sz)
        except Exception:
            plot.set_title("t1_ge data error",fontsize=sz)

        ##### resonator stark data ####
        rstark_p_excited_in_round = rstark.get_round(round, plot=False)
        plot = ax[1][0]
        try:
            plot.plot(rstark_freqs, rstark_p_excited_in_round, label=f'round {round + 1}')
            plot.set_xlabel('stark shift [MHz]',fontsize=sz)
            plot.set_ylabel('P(e)',fontsize=sz)
            plot.set_title('stark tone @ resonator frequency',fontsize=sz)
            plot.legend()
        except Exception:
            plot.set_title("res stark spec data error",fontsize=sz)

        ##### stark spec data ####
        stark_p_excited_in_round = stark.get_round(round, plot=False)
        plot = ax[1][1]
        try:
            plot.plot(stark_freqs, stark_p_excited_in_round, label=f'round {round + 1}')
            plot.set_xlabel('stark shift [MHz]')
            plot.set_ylabel('P(e)')
            plot.set_title('stark tone @ fixed detuning')
            plot.legend()
        except Exception:
            plot.set_title("stark spec data error",fontsize=sz)

        ##### ssf data ####
        theta0, threshold0, fid0, ig_new, qg_new, ie_new, qe_new, xg, yg, xe, ye = ssf_ge.get_round(round)
        plot = ax[1][2]
        try:
            plot.scatter(ig_new, qg_new, c='b', label='g', s=2)
            plot.scatter(ie_new, qe_new, c='r', label='e', s=2)
            plot.set_title(f'ssf_ge: theta = {np.round(theta0, 3)}, threshold = {np.round(threshold0, 2)}', fontsize=sz)
            plot.scatter(xg, yg, c='k', s=6)
            plot.scatter(xe, ye, c='k', s=6)
            plot.set_xlabel('I [a.u.]', fontsize=sz)
            plot.set_ylabel('Q [a.u.]', fontsize=sz)
            plot.plot([threshold0, threshold0], [np.min(qe_new), np.max(qe_new)], 'k:', linewidth=2)
            plot.legend(fontsize=sz)
            plot.set_aspect("equal")
        except Exception:
            plot.set_title("ssf_ge data error",fontsize=sz)


    fig.suptitle(f'{substudy} dataset {dataset} qubit {QubitIndex + 1}')

if analysis_flags['g-e_optimization_report']:
    fig, ax = plt.subplots(3,3, layout='constrained', figsize=[12,8])
    fig.suptitle(f"g-e optimization for qubit {QubitIndex + 1} dataset: {dataset} {substudy}", fontsize=14)
    plt.rcParams['font.size'] = 10 #this doesn't work

    plot = ax[0][0]
    # try:
    rspec_mag, rspec_freq = rspec_ge.get_round(0, plot=False)
    plot.plot(np.array(rspec_probe_freqs) + rspec_freq_centers[0], rspec_mag)
    plot.plot([rspec_freq, rspec_freq], [np.min(rspec_mag), np.max(rspec_mag)], 'r:')
    plot.set_xlabel('resonator probe frequency [MHz]',fontsize=sz)
    plot.set_ylabel('I,Q magnitude [a.u.]',fontsize=sz)
    plot.set_title(f'res_ge {np.round(rspec_freq,2)} MHz, round {0 + 1} of {rspec_n}',fontsize=sz)
    # except Exception:
    #     plot.set_title("rspec_ge data error",fontsize=sz)

    plot = ax[0][1]
    # try:
    plot.errorbar(get_abs_min(start_opt_rspec, rspec_dates), rspec_freqs, fmt='o')
    plot.set_xlabel('time [min]',fontsize=sz)
    plot.set_ylabel('resonator frequency [MHz]',fontsize=sz)
    plot.set_title('rspec_ge timestream',fontsize=sz)
    # except Exception:
    #     plot.set_title("rspec_ge data error",fontsize=sz)

    ###qspec-ge####
    plot = ax[0][2]
    # try:
    opt_qfreq, opt_qfreq_err, opt_qfwhm, opt_qspec_fit = opt_qspec_ge.get_round(0, plot=False)
    opt_qspec_mag = np.sqrt(np.square(opt_qspec_I) + np.square(opt_qspec_Q))
    plot.plot(opt_qspec_probe_freqs, np.transpose(opt_qspec_mag))
    plot.plot(opt_qspec_probe_freqs, opt_qspec_fit, label='Lorentzian')
    plot.plot([opt_qfreq, opt_qfreq], [np.min(opt_qspec_mag), np.max(opt_qspec_mag)], 'r:')
    plot.legend(loc='best',fontsize=sz)
    plot.set_xlabel('qubit probe frequency [MHz]',fontsize=sz)
    plot.set_ylabel('I,Q magnitude [a.u.]',fontsize=sz)
    plot.set_title(f'qspec_ge: {np.round(opt_qfreq, 2)} +/- {np.round(opt_qfreq_err, 2)} MHz, fwhm: {np.round(opt_qfwhm, 2)} MHz',fontsize=sz)
    # except Exception:
    #     plot.set_title("qspec_ge data error",fontsize=sz)

    plot = ax[1][0]
    # try:
    plot.errorbar(get_abs_min(start_opt_qspec, opt_qspec_dates), opt_qspec_freqs, opt_qspec_errs, fmt='o')
    plot.set_xlabel('time [min]',fontsize=sz)
    plot.set_ylabel('qubit frequency [MHz]',fontsize=sz)
    plot.set_title('qspec_ge timestream',fontsize=sz)
    # except Exception:
    #     plot.set_title("qspec_ge data",fontsize=sz)

    ### t1 ####
    plot = ax[1][1]
    try:
        opt_q1_fit_exponential, opt_T1_err, opt_T1_est = opt_t1_ge.get_round(0, plot=True)
        plot.plot(opt_delay_times, opt_t1_p_excited[0])
        plot.plot(opt_delay_times, opt_q1_fit_exponential, 'k:')
        plot.legend(fontsize=sz)
        plot.set_title(f't1_ge: {opt_T1_est:.2f} +/- {opt_T1_err:.2f} us',fontsize=sz)
        plot.set_ylabel('P(e)',fontsize=sz)
        plot.set_xlabel('delay time [us]',fontsize=sz)
    except Exception:
        plot.set_title("t1_ge data error",fontsize=sz)

    ### amp rabi ####
    plot = ax[1][2]
    # try:
    pi_amp, cosine_fit, mag = amp_rabi_ge.get_round(0)
    plot.plot(rabi_gains, mag)
    plot.plot(rabi_gains, cosine_fit, label='cosine')
    plot.set_title(f'amp_rabi_ge: {pi_amp:.2f} a.u.', fontsize=sz)
    plot.set_ylabel('I,Q magnitude [a.u.]', fontsize=sz)
    plot.set_xlabel('gain [a.u.]', fontsize=sz)
    plot.legend(fontsize=sz)
    # except Exception:
    #     plot.set_title("amp_rabi_ge data error",fontsize=sz)

    ### resonator offset frequency optimization ###
    plot = ax[2][0]
    plot.set_title("coming soon: resonator offset frequency",fontsize=sz)

    #### ssf ######
    plot = ax[2][1]
    # try:
    theta0, threshold0, fid0, ig_new, qg_new, ie_new, qe_new, xg, yg, xe, ye = opt_ssf_ge.get_round(0)
    plot.scatter(ig_new, qg_new, c='b',label='g',s=2)
    plot.scatter(ie_new, qe_new, c='r',label='e',s=2)
    plot.set_title(f'ssf_ge: theta = {np.round(theta0,3)}, threshold = {np.round(threshold0,2)}', fontsize=sz)
    plot.scatter(xg,yg,c='k',s=6)
    plot.scatter(xe, ye, c='k', s=6)
    plot.set_xlabel('I [a.u.]', fontsize=sz)
    plot.set_ylabel('Q [a.u.]', fontsize=sz)
    plot.plot([threshold0, threshold0],[np.min(qe_new), np.max(qe_new)], 'k:', linewidth=2)
    plot.legend(fontsize=sz)
    plot.set_aspect("equal")
    # except Exception as e:
    #     raise e
    #     plot.set_title("ssf_ge data error",fontsize=sz)

    plot = ax[2][2]
    # try:
    xlims = [np.min(ig_new), np.max(ie_new)]
    ng, binsg,pg = plot.hist(ig_new, bins=100, range=xlims, color='b', label='g', alpha=0.5)
    ne, binse, pe = plot.hist(ie_new, bins=100, range=xlims, color='r', label='e', alpha=0.5)
    plot.plot([threshold0, threshold0], [0, np.max(ne)*1.2], 'k:', linewidth=2)
    plot.set_xlabel('I [a.u.]',fontsize=sz)
    plot.set_title(f'ssf_ge: fidelity = {np.round(fid0,3) *100} %',fontsize=sz)

    # except Exception as e:
    #     raise e
    #     plot.set_title("ssf_ge data error",fontsize=sz)

plt.show()
