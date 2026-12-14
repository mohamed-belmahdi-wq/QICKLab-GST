"""
AnaRSpec.py

This looks at a resonator spectroscopy sweep and finds the readout resonance frequency. It also calculates the linewidth kappa.

Dependencies:
    - AnalysisClass, datahandling, datetime, fit_tools, lmfit, matplotlib, numpy, os, scipy

Usage:
    Import the module and use the functions such as AnaRSpec, rspec_demo, load_all, run_analysis, get_round and others as needed.

Theme of this file:
This file performs generic data analysis. If you want to do hardware control, please go to src/qicklab/hardware. For pulse generation code, please go to src/qicklab/hardware/programs.
"""

import os, datetime
import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import lmfit
from lmfit import Minimizer
import matplotlib.pyplot as plt
from matplotlib import gridspec

from ..datahandling.datafile_tools import find_h5_files, load_h5_data, process_h5_data, get_data_field
from .AnalysisClass import AnalysisClass
from .fit_tools.fit_tools import find_circle
from .fit_tools.fit_functions import min_one_Cavity_dip, cavity_DCM, one_cavity_peak_abs

class AnaRSpec(AnalysisClass):

    expt_name = "res_ge"
    datagroup = 'Res'
    folder = "optimization"
    
    required_ana_keys = []
    optional_ana_keys = ["data_format","MC_iterations","MC_rounds","MC_step_const","data_source"]

    def load_all(self, verbose=False):
        ## Create a container for the output
        analysis_data = {}

        ## Find all the H5 files for this dataset
        h5_files, data_path, n = find_h5_files(self.data_dir, self.dataset, self.expt_name, 
            qubit_index=self.qubit_index,
            folder=self.folder)

        ## default to only amplitude saved from resonator spec and Lorentzian fit to get fR
        self.data_format = "amplitude" if "data_format" not in self.ana_params.keys() else self.ana_params["data_format"]

        ok_data_formats = ["IQ", "amplitude"]
        if self.data_format not in ok_data_formats:
            raise Exception("ERROR: select valid rspec data format from: " + ",".join(ok_methods))
        if verbose: print("Using data format:", self.data_format, "for rspec analysis.")


        if self.data_format == "IQ":
            ## for rspec jcsrun7, resonator spectroscopy uses same program ...
            ## but I,Q data is saved for DCM fit
            ## can extract fR, Ql, Qi, Qc
            ## frequency sweep is saved as actual values
            ## single channel readout

            dates = []
            I = []
            Q = []

            ## For each file in the dataset, load the data, pull specific data fields,
            ## and save it to the output dictionary
            #h5_files = [h5_files[self.qubit_index]]
            h5_files = h5_files[(0+ 2000*self.qubit_index):(2000+2000*self.qubit_index)]
            print(np.shape(h5_files))
            for i, h5_file in enumerate(h5_files):
                print(i)
                ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
                load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)
                freq_sweep = get_data_field(load_data, self.datagroup, self.qubit_index, 'freq_sweep')
                gain_sweep = get_data_field(load_data, self.datagroup, self.qubit_index, 'gain_sweep')

                ## For every file add its data
                timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
                dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))

                this_I = get_data_field(load_data, self.datagroup, self.qubit_index, 'I',steps=len(gain_sweep),reps=len(freq_sweep))
                this_Q = get_data_field(load_data, self.datagroup, self.qubit_index, 'Q',steps=len(gain_sweep),reps=len(freq_sweep))

                I.append(this_I)
                Q.append(this_Q)

            ## Save the necessary data to the dictionary
            analysis_data["dates"] = dates
            #analysis_data["n"] = n
            analysis_data["n"] = 2000
            analysis_data["freq_sweep"] = freq_sweep
            analysis_data["gain_sweep"] = gain_sweep
            analysis_data["I"] = I
            analysis_data["Q"] = Q

        elif self.data_format == "amplitude":
            ## for rspec prior to run 7, data is saved as amplitude of I,Q signal
            ## fit fR from lorentzian of amplitude
            ## can extract fR (though may be error if peak is asymmetrical)
            ## frequency sweep is saved as center frequency and array of difference from center
            ## multiplexed readout, amplitude array has dimension n_qubits

            dates = []
            rspec_freqs = []
            rspec_freq_centers = []
            rspec_amps = []

            ## For each file in the dataset, load the data, pull specific data fields,
            ## and save it to the output dictionary.
            for i,h5_file in enumerate(h5_files):

                ## Load the selected H5 data into a dictionary, pull the frequency info from the first one
                load_data = load_h5_data(os.path.join(data_path, h5_file), self.datagroup, save_r=1)

                if i==0:
                    rspec_probe_freqs = get_data_field(load_data, self.datagroup, self.qubit_index,'freq_pts')
                    amp_idx = np.arange(len(rspec_probe_freqs)) + self.qubit_index * len(rspec_probe_freqs)

                ## For every file add its data
                timestamps = get_data_field(load_data, self.datagroup, self.qubit_index, 'Dates')
                dates.append(datetime.datetime.fromtimestamp(timestamps[0][0]))

                rspec_amp0 = get_data_field(load_data, self.datagroup, self.qubit_index, 'Amps')
                rspec_amps.append(rspec_amp0[amp_idx])

                rspec_freq_centers.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'freq_center')[self.qubit_index])
                rspec_freqs.append(get_data_field(load_data, self.datagroup, self.qubit_index, 'Found Freqs')[self.qubit_index])
            
            ## Save the necessary data to the dictionary
            analysis_data["dates"] = dates
            analysis_data["n"] = n
            analysis_data["probe_freqs"] = rspec_probe_freqs
            analysis_data["mags"] = rspec_amps
            analysis_data["freqs"] = rspec_freqs
            analysis_data["freq_centers"] = rspec_freq_centers

            # save the full H5 paths so the aggregator can copy them out to be used for analysis/debugging
            analysis_data["h5_files"] = [os.path.join(data_path, f) for f in h5_files]

        ## Save the output dictionary to the class instance and then return it
        self.analysis_data = analysis_data
        return analysis_data


    def run_analysis(self, verbose=False):
        ## Create a container for the output
        analysis_result = {}

        if self.data_format == "IQ":
            MC_iterations = 100 if "MC_iterations" not in self.ana_params.keys() else self.ana_params["MC_iterations"]
            MC_rounds = 100 if "MC_rounds" not in self.ana_params.keys() else self.ana_params["MC_rounds"]
            MC_step_const = 0.3 if "MC_step_const" not in self.ana_params.keys() else self.ana_params["MC_rounds"]

            ## For each file in the dataset, use the information saved in self.analysis data to
            ## do something, and save it to the output dictionary.

            fR = np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"])))
            Ql = np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"])))
            Qi = np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"])))
            Qc = np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"])))
            conf_array = np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"]),6))
            cable_delay = np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"])))
            kappa= np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"])))
            phi= np.zeros((self.analysis_data["n"], len(self.analysis_data["gain_sweep"])))

            for i in np.arange(0, self.analysis_data["n"]):
                for g,gain in enumerate(self.analysis_data["gain_sweep"]):
                    this_I = self.analysis_data["I"][i][g]
                    this_Q = self.analysis_data["Q"][i][g]

                    phase_corrected, linear_magnitude_corrected, magnitude_corrected, this_cable_delay = self.preprocess_signal(self.analysis_data["freq_sweep"]/1000, this_I, this_Q)
                    this_xdata, this_ydata, this_Ql, this_Qi, this_Qc, this_fR, this_phi, this_kappa, this_conf_array = self.diameter_correction_fit(self.analysis_data["freq_sweep"]/1000,
                                                                                                       phase_corrected,
                                                                                                       linear_magnitude_corrected)

                    #self.plot_DCM(this_xdata, this_ydata, this_Ql, this_Qi, this_Qc, this_fR, this_phi, this_kappa, this_conf_array)
                    #plt.show()

                    Ql[i][g] = this_Ql
                    Qi[i][g] = this_Qi
                    Qc[i][g] = this_Qc
                    fR[i][g] = this_fR
                    phi[i][g] = this_phi
                    kappa[i][g] = this_kappa
                    conf_array[i][g][:] = this_conf_array
                    cable_delay[i][g] = this_cable_delay

        ## Save the output dictionary to the class instance and then return it
        analysis_result["Ql"] = Ql
        analysis_result["Qi"] = Qi
        analysis_result["Qc"] = Qc
        analysis_result["fR"] = fR * 1000 #convert GHz to MHz
        analysis_result["cable_delay"] = cable_delay
        analysis_result["phi"] = phi
        analysis_result["kappa"] = kappa
        analysis_result["confidence"] = conf_array

        self.analysis_result = analysis_result
        return analysis_result

    def get_round(self, rnd, plot=False):
        return self.get_rspec_freq_in_round( 
            self.analysis_data["freqs"], 
            self.analysis_data["mags"], 
            rnd, 
            self.analysis_data["n"], 
            plot=plot)

    def get_rspec_freq_in_round(self, rspec_freqs, rspec_mags, round, n, plot=False):
        rspec_mag = rspec_mags[round]
        rspec_freq = rspec_freqs[round]

        #if plot:

            #title = (f'dataset {self.dataset} qubit {self.QubitIndex} round {round + 1} of {n}: ' +
            #         f'rotated I,Q shots for t1_ge at delay time: {np.round(delay_times[idx],2)} us')

            #_, _ = plot_rspec_simple(qspec_probe_freqs, thisI, thisQ, fitcurve=qspec_fit, title=title)

        return rspec_mag, rspec_freq

    def preprocess_signal(self, freq_sweep, I, Q, preprocess_method="linear", endpoints=10):
        ## pre-processes I,Q data for DCM circle fit
        ## remove cable delay and normalize phase/magnitude of S21

        data_source = "QICK" if "data_source" not in self.ana_params.keys() else self.ana_params["data_source"],


        #iq_complex = np.multiply(I, np.exp(1j*Q)) ##check if this is correct

        if data_source[0] == "VNA":
            if verbose: print("reading in VNA data")
            phase = np.unwrap(Q)
            magnitude = I

        else:

            iq_complex = I + 1j * Q ## FOR QICK I,Q DATA
            phase = np.unwrap(np.angle(iq_complex)) #radians
            linear_magnitude = np.abs(iq_complex)
            magnitude = np.log10(linear_magnitude)*20 #dB scale

        if preprocess_method == "linear":
            #get cable_delay from linear fit of phase data on number of endpoints at edges of frequency sweep, away from resonance
            cable_delay, intercept, r_value, p_value, std_err = stats.linregress(
                np.append(freq_sweep[0:endpoints], freq_sweep[-endpoints:]),
                np.append(phase[0:endpoints], phase[-endpoints:]))

            phase_corrected = np.subtract(phase, cable_delay * freq_sweep) #remove cable delay
            phase_corrected = np.subtract(phase_corrected, intercept) #rotate off-resonant point to (1,0i) in complex plane

            ##normalize magnitude of S21
            slope2, intercept2, r_value2, p_value2, std_err2 = stats.linregress(
                np.append(freq_sweep[0:endpoints], freq_sweep[-endpoints:]), np.append(magnitude[0:endpoints], magnitude[-endpoints:]))
            magnitude_corrected = np.subtract(magnitude, slope2 * freq_sweep + intercept2)
            linear_magnitude_corrected = 10 ** (magnitude_corrected/20)

        return phase_corrected, linear_magnitude_corrected, magnitude_corrected, cable_delay

    def get_initial_guess(self, freq_sweep, data_complex):

        def find_nearest(array, value):
            idx = (np.abs(array - value)).argmin()
            val = array[idx]
            return val, idx

        ###### get initial guess ########
        # find circle that matches the data
        x_c, y_c, r = find_circle(np.real(data_complex), np.imag(data_complex))
        # define complex number to house circle center location data
        z_c = x_c + 1j * y_c

        ## move gap of circle to (0,0)
        # Center point P at (0,0)
        ydata = data_complex - 1
        # Shift guide circle to match data shift
        z_c = z_c - 1

        # determine the angle to the center of the fitting circle from the origin
        phi = np.angle(-z_c)
        freq_idx = np.argmax(np.abs(ydata))
        f_c = freq_sweep[freq_idx]

        # rotate resonant freq to minimum
        ydata = ydata * np.exp(-1j * phi)
        z_c = z_c * np.exp(-1j * phi)

        # diameter of the circle found from getting distance from (0,0) to resonance frequency data point (possibly should be using fit circle)
        Q_Qc = np.max(np.abs(ydata))
        y_temp = np.abs(np.abs(ydata) - np.max(np.abs(ydata)) / 2 ** 0.5)

        # find min value in y_temp on one half of circle from resonance frequency
        _, idx1 = find_nearest(y_temp[0:freq_idx], 0)
        # find min value in y_temp on other half of circle from resonance frequency
        _, idx2 = find_nearest(y_temp[freq_idx:], 0)
        # add index of resonance frequency to get correct index for idx2
        idx2 = idx2 + freq_idx
        # bandwidth of frequencies
        kappa = abs((freq_sweep[idx1] - freq_sweep[idx2]))

        Q = f_c / kappa
        Qc = Q / Q_Qc
        # fits parameters for the 3 terms given in p0 (this is where Qi and Qc are actually guessed)
        popt, pcov = curve_fit(one_cavity_peak_abs, freq_sweep, np.abs(ydata), p0=[Q, Qc, f_c],
                               bounds=(0, [np.inf] * 3))
        Q = popt[0]
        Qc = popt[1]
        init_guess = [Q, Qc, f_c, phi]
        return init_guess

    def extract_near_res(self, x_raw: np.ndarray,
                         y_raw: np.ndarray,
                         f_res: float,
                         kappa: float,
                         extract_factor: int = 1):
        """Extracts portions of spectrum of kappa within resonance.

        Args:
            x_raw: X-values of spectrum to extract from.
            y_raw: Y-values of spectrum to extract from.
            f_res: Resonant frequency about which to extract data.
            kappa: Width about f_res to extract.
            extract_factor: Multiplier for kappa.

        Returns:
            Extracted spectrum kappa about f_res.
        """
        # starting resonance to add to fit
        xstart = f_res - extract_factor / 2 * kappa
        # final resonance to add to fit
        xend = f_res + extract_factor / 2 * kappa
        x_temp = []
        y_temp = []
        # xdata is new set of data to be fit, within extract_factor times the bandwidth, ydata is S21 data to match indices with xdata
        for i, freq in enumerate(x_raw):
            if (freq > xstart and freq < xend):
                x_temp.append(freq)
                y_temp.append(y_raw[i])

        if len(y_temp) < 5:
            print("Less than 5 Data points to fit data, not enough points near resonance, attempting to fit anyway")
        if len(x_temp) < 1:
            raise Exception(">Failed to extract data from designated bandwidth")

        return np.asarray(x_temp), np.asarray(y_temp)

    def least_squares_fit(self, params, xdata, ydata, MC_fix=[]):
        """Minimizes parameter values for the given function and transmission data

        Args:
            params: guess for correct values of the fit parameters
            xdata: array of frequency data points
            ydata: array of S21 data points

        Returns:
            minimized parameter values, 95% confidence intervals for those parameter values
        """
        try:
            minner = Minimizer(min_one_Cavity_dip, params, fcn_args=(xdata, ydata))
            result = minner.minimize(method='least_squares')

            fit_params = result.params
            parameter = fit_params.valuesdict()
            # extracts the actual value for each parameter and puts it in the fit_params list
            fit_params = [value for _, value in parameter.items()]
        except:
            print(">Failed to minimize data for least squares fit")
            print(">Confidence intervals unknown and given as 0.0")
            fit_params = None
            conf_array = [0, 0, 0, 0, 0, 0]
            return fit_params, conf_array

        try:
            p_names = []
            for parameter in params:
                if parameter not in MC_fix:
                    p_names.append(parameter)

            ci = lmfit.conf_interval(minner, result, p_names=p_names, sigmas=[2])

            # confidence interval for Q
            Q_conf = max(np.abs(ci['Q'][1][1] - ci['Q'][0][1]), np.abs(ci['Q'][1][1] - ci['Q'][2][1]))

            # confidence interval for Qi
            Qi = ((ci['Q'][1][1]) ** -1 - np.real(ci['Qc'][1][1] ** -1 * np.exp(1j * fit_params[3]))) ** -1
            Qi_neg = Qi - ((ci['Q'][0][1]) ** -1 - np.real(
                            ci['Qc'][2][1] ** -1 * np.exp(1j * fit_params[3]))) ** -1
            Qi_pos = Qi - ((ci['Q'][2][1]) ** -1 - np.real(
                            ci['Qc'][0][1] ** -1 * np.exp(1j * fit_params[3]))) ** -1
            Qi_conf = max(np.abs(Qi_neg), np.abs(Qi_pos))

            # confidence interval for Qc
            Qc_conf = max(np.abs(ci['Qc'][1][1] - ci['Qc'][0][1]), np.abs(ci['Qc'][1][1] - ci['Qc'][2][1]))
            Qc_Re = 1 / np.real(np.exp(1j * fit_params[3]) / ci['Qc'][1][1])
            Qc_Re_neg = 1 / np.real(np.exp(1j * fit_params[3]) / ci['Qc'][0][1])
            Qc_Re_pos = 1 / np.real(np.exp(1j * fit_params[3]) / ci['Qc'][2][1])
            Qc_Re_conf = max(np.abs(Qc_Re - Qc_Re_neg), np.abs(Qc_Re - Qc_Re_pos))

            # confidence interval for phi
            phi_conf = max(np.abs(ci['phi'][1][1] - ci['phi'][0][1]), np.abs(ci['phi'][1][1] - ci['phi'][2][1]))

            # confidence interval for resonance frequency
            w1_conf = max(np.abs(ci['w1'][1][1] - ci['w1'][0][1]), np.abs(ci['w1'][1][1] - ci['w1'][2][1]))

            # Array of confidence intervals
            conf_array = [Q_conf, Qi_conf, Qc_conf, Qc_Re_conf, phi_conf, w1_conf]

        except Exception as e:
            print(e)
            print(">Failed to find confidence intervals for least squares fit")
            conf_array = [0, 0, 0, 0, 0, 0]

        return fit_params, conf_array

    def monte_carlo_fit(self, xdata=None, ydata=None, parameter=None, MC_fix=[], MC_rounds=20, MC_step_const=1):

        ## obtain predicted S21 data based on initial parameters
        ydata_initial = cavity_DCM(xdata, *parameter)
        error = np.linalg.norm(ydata - ydata_initial) / len(xdata)
        error_0 = error

        counts = 0
        while counts < MC_rounds:
            counts = counts + 1
            # generate an array of 4 random numbers between -0.5 and 0.5 in the format [r,r,r,r] where r is each of the random numbers times the step constant
            random = MC_step_const * (np.random.random_sample(len(parameter)) - 0.5)
            if 'Q' in MC_fix:
                random[0] = 0
            if 'Qi' in MC_fix:
                random[0] = 0
            if 'Qc' in MC_fix:
                random[1] = 0
            if 'w1' in MC_fix:
                random[2] = 0
            if 'phi' in MC_fix:
                random[3] = 0
            if 'Qa' in MC_fix:
                random[3] = 0
            # Generate new parameter to test
            random[3] = random[3] * 0.1
            random = np.exp(random)
            new_parameter = np.multiply(parameter, random)
            new_parameter[3] = np.mod(new_parameter[3], 2 * np.pi)

            # new set of data with new parameters
            ydata_MC = cavity_DCM(xdata, *new_parameter)
            # check new error with new set of parameters
            new_error = np.linalg.norm(ydata_MC - ydata) / len(xdata)
            if new_error < error:
                parameter = new_parameter
                error = new_error

        ## check if error is better than start
        if error < error_0:
            stop_MC = False
            print('Monte Carlo fit got better fitting parameters')
        else:
            stop_MC = True
        return parameter, stop_MC, error

    def diameter_correction_fit(self, freq_sweep, phase, linear_magnitude, MC_iterations = 20):

        #complex_data = linear_magnitude + 1j*phase
        complex_data = np.multiply(linear_magnitude, np.exp(1j * phase))

        ## get initial guess
        init_guess = self.get_initial_guess(freq_sweep, complex_data)
        freq_guess = init_guess[2]
        kappa_guess = init_guess[2]/init_guess[0]

        ## Extract data near resonant frequency to fit
        xdata, ydata = self.extract_near_res(freq_sweep, complex_data, freq_guess, kappa_guess, extract_factor=200)
        # xdata is new set of data to be fit, within extract_factor times the bandwidth
        # ydata is S21 data to match indices with xdata

        #define parameters from initial guess for John Martinis and monte_carlo_fit
        #initialize parameter class, min is lower bound, max is upper bound, vary = boolean to determine if parameter varies during fit
        params = lmfit.Parameters()
        params.add('Q', value=init_guess[0], vary=True, min=init_guess[0]*0.5, max=init_guess[1]*1.5)
        params.add('Qc', value=init_guess[1], vary=True, min=init_guess[1] * 0.8, max=init_guess[1] * 1.2)
        params.add('w1', value=init_guess[2], vary=True, min=init_guess[2] * 0.9, max=init_guess[2] * 1.1)
        params.add('phi', value=init_guess[3], vary=True, min=-np.pi, max=np.pi)

        # Fit data to least squares fit for respective fit type
        fit_params, conf_array = self.least_squares_fit(params, xdata, ydata)

        MC_counts = 0
        error = [10] ### why set to 10? just something large to begin with??
        stop_MC = False
        continue_condition = (MC_counts < MC_iterations) and (stop_MC == False)  # MC_iteration equals 5 by default
        output_params = []

        while continue_condition:
            # run a Monte Carlo fit on just minimized data to test if parameters trapped in local minimum
            MC_param, stop_MC, error_MC = self.monte_carlo_fit(xdata, ydata, fit_params)
            error.append(error_MC)
            if error[MC_counts] < error_MC:
                stop_MC = True

            output_params.append(MC_param)

            MC_counts = MC_counts + 1
            continue_condition = (MC_counts < MC_iterations) and (stop_MC == False)

            if continue_condition == False:
                output_params = output_params[MC_counts - 1]

        error = min(error)

        # if monte carlo fit got better results than initial minimization, run a minimization on the monte carlo parameters
        if output_params[0] != fit_params[0]:
            params2 = lmfit.Parameters()  # initialize parameter class, min is lower bound, max is upper bound, vary = boolean to determine if parameter varies during fit
            params2.add('Q', value=output_params[0], vary=True, min=output_params[0] * 0.5,
                            max=output_params[0] * 1.5)
            params2.add('Qc', value=output_params[1], vary=True, min=output_params[1] * 0.8,
                        max=output_params[1] * 1.2)
            params2.add('w1', value=output_params[2], vary=True, min=output_params[2] * 0.9,
                        max=output_params[2] * 1.1)
            params2.add('phi', value=output_params[3], vary=True, min=output_params[3] * 0.9,
                            max=output_params[3] * 1.1)
            output_params, conf_array = self.least_squares_fit(params2, xdata, ydata)

        Ql = output_params[0]
        Qc = output_params[1]
        fR = output_params[2]
        phi = output_params[3]
        kappa = fR / Ql
        Qi = (Ql ** -1 - np.real(Qc ** -1)) ** -1

        return xdata, ydata, Ql, Qi, Qc, fR, phi, kappa, conf_array

    def plot_DCM(self, xdata, ydata, Ql, Qi, Qc, fR, phi, kappa, conf_array, title="Diameter Correction Method fit"):
        fig = plt.figure(constrained_layout=True, figsize=(10, 5))
        gs = gridspec.GridSpec(2,4, figure=fig)
        fig.suptitle(title)

        xfit = np.linspace(np.min(xdata), np.max(xdata),num=5000)
        yfit = cavity_DCM(xfit, Ql, Qc, fR, phi)
        fR_idx = (np.abs(xfit - fR)).argmin()

        ## plot magnitude vs. frequency and fit
        ax = fig.add_subplot(gs[0, 0:2])
        ax.scatter(xdata, np.real(ydata), color='steelblue', marker='o', s=20, label='data')
        ax.plot(xfit, np.real(yfit), color='navy', label='DCM fit',linewidth=1.5)
        ax.scatter(fR, np.real(yfit[fR_idx]),marker='*',s=75,color='firebrick',label='resonant frequency')
        ax.set_xlabel('Frequency [MHz]')
        ax.set_ylabel('linear magnitude')
        ax.legend()

        ## plot phase vs. frequency and fit
        ax = fig.add_subplot(gs[1, 0:2])
        ax.scatter(xdata, np.imag(ydata), color='steelblue', marker='o', s=20, label='data')
        ax.plot(xfit, np.imag(yfit), color='navy', label='DCM fit',linewidth=1.5)
        ax.scatter(fR, np.imag(yfit[fR_idx]), marker='*', s=75, color='firebrick', label='resonant frequency')
        ax.set_xlabel('Frequency [MHz]')
        ax.set_ylabel('Phase [rad]')
        ax.legend()

        ## plot circle and circle fit
        ax = fig.add_subplot(gs[:,2:4])
        ax.scatter(np.real(ydata),np.imag(ydata), color='steelblue', marker='o', s=20, label='data')
        ax.plot(np.real(yfit), np.imag(yfit), color='navy', label='DCM fit',linewidth=1.5)
        ax.scatter(np.real(yfit[fR_idx]), np.imag(yfit[fR_idx]), marker='*', s=75, color='firebrick', label='resonant frequency')
        ax.set_xlabel('linear magnitude')
        ax.set_ylabel('Phase [rad]')
        ax.legend(loc='upper right')

        #display results on plot
        textstr = 'Ql = ' + '%s' % float('{0:.10g}'.format(Ql)) + r"+/-" + '%s' % float(
            '{0:.1g}'.format(conf_array[0])) + \
                  '\n' + r'Qi = ' + '%s' % float('{0:.10g}'.format(Qi)) + r"+/-" + '%s' % float(
            '{0:.1g}'.format(conf_array[1])) + \
                  '\n' + r'Qc = ' + '%s' % float('{0:.10g}'.format(Qc)) + r"+/-" + '%s' % float(
            '{0:.1g}'.format(conf_array[2])) + \
                  '\n' + r'phi = ' + '%s' % float('{0:.10g}'.format(phi)) + r"+/-" + '%s' % float(
            '{0:.1g}'.format(conf_array[4])) + ' radians' + \
                  '\n' + r'fR = ' + '%s' % float('{0:.10g}'.format(fR)) + r"+/-" + '%s' % float(
            '{0:.1g}'.format(conf_array[5])) + ' GHz'
        ax.text(np.mean((np.max(np.real(ydata)), np.min(np.real(ydata)))),0.0, textstr, horizontalalignment='center',verticalalignment='center')

        return fig


def rspec_demo(data_dir, dataset='2025-04-15_21-24-46', QubitIndex=0, selected_round=[10, 73]):
    rspec = AnaRSpec(data_dir, dataset, QubitIndex)
    data = rspec.load_all()
    result = rspec.run_analysis()
    
    outdata = {}
    for rnd in selected_round:
        outdata[rnd] = rspec.get_round(rnd)

    rspec.cleanup()
    return result, outdata

