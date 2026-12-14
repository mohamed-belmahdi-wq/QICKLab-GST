"""
ssf_plotting.py

This draws two-dimensional IQ scatter plots. It also generates confusion matrices to show single-shot assignment issues.

Dependencies:
    - analysis, datahandling, datetime, math, matplotlib, numpy, os

Usage:
    Import the module and use the functions such as plot_shots, plot_ssf_ge_thresh, plot_ssf_histogram, plot_single_shot, plot_single_shot_gefh and others as needed.

Theme of this file:
This file is meant strictly for making plots. If you want to do data saving, please go to src/qicklab/datahandling. For complex statistical calculations, please go to src/qicklab/analysis.
"""

import os
import math
import datetime

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.ticker import MaxNLocator

from ...datahandling.datafile_tools import DATETIME_FMT
from ...analysis.fit_tools.fit_tools import ssf_fit_two_gaussians_midpoint


def plot_shots(Ivals, Qvals, states, rotated=False, title=None, ax=None):
	if title is not None and not isinstance(title, str):
		raise TypeError("'title' must be a string if provided.")

	if ax is None: fig, ax = plt.subplots()
	else: fig = None
	ax.scatter(Ivals, Qvals, c=states)
	ax.set_xlabel('I\' [a.u.]' if rotated else 'I [a.u.]')
	ax.set_ylabel('Q\' [a.u.]' if rotated else 'Q [a.u.]')
	ax.set_aspect('equal')
	if title is not None: ax.set_title(title)
	return fig, ax


def plot_ssf_ge_thresh(QubitIndex: int, ig_new: np.ndarray, ie_new: np.ndarray, plotting_path: str, numbins: int = 64, figure_quality: int = 200, suptitle = None):
	"""
	Plots the SSF data + the two gaussian fits + the means of the gaussians + the g-e threshold for visualization.
	ig_new is the rotated I data for the ground state in a g-e SSF measurement.
	ie_new is the rotated I data for the first excited state in a g-e SSF measurement.
	QubitIndex is expected to start at 0 for qubit 1 and so forth.
	"""
	if suptitle is not None and not isinstance(suptitle, str):
		raise TypeError("'title' must be a string if provided.")

	os.makedirs(plotting_path, exist_ok=True)

	# fit & extract numbers
	thresh, means, sigmas, weights, ground_idx, excited_idx = ssf_fit_two_gaussians_midpoint(ig_new, ie_new)

	# plot to check things fitted correctly
	fig, ax = plt.subplots(figsize=(7, 4))
	all_i = np.concatenate([ig_new, ie_new])

	# Optional: for  histogram of *all* shots (does not show population overlaps), uncomment if needed.
	# n, edges, _ = ax.hist(all_i, bins=numbins, alpha=0.35, color="grey", label="all shots")
	# counts, edges = np.histogram(all_i, bins=numbins) # just extracting edges

	# Plot g and e histograms separately (shows populations that overlap)
	edges = np.linspace(all_i.min(), all_i.max(), numbins + 1)
	ax.hist(ig_new, bins=edges, alpha=0.55, color="royalblue", label="g-state")
	ax.hist(ie_new, bins=edges, alpha=0.55, color="crimson", label="e-state")

	x_grid = np.linspace(all_i.min(), all_i.max(), 400)
	g_pdf = (weights[ground_idx] /
			 (np.sqrt(2 * np.pi) * sigmas[ground_idx]) *
			 np.exp(-0.5 * ((x_grid - means[ground_idx]) /
							sigmas[ground_idx]) ** 2))
	e_pdf = (weights[excited_idx] /
			 (np.sqrt(2 * np.pi) * sigmas[excited_idx]) *
			 np.exp(-0.5 * ((x_grid - means[excited_idx]) /
							sigmas[excited_idx]) ** 2))

	# Component-specific scaling, to plot the y-axis in counts instead of probability densities
	counts_g, _ = np.histogram(ig_new, bins=edges)
	counts_e, _ = np.histogram(ie_new, bins=edges)

	peak_g = counts_g.max()
	peak_e = counts_e.max()

	# factor that makes the PDF peak equal the tallest bar
	scale_g = peak_g / g_pdf.max()
	scale_e = peak_e / e_pdf.max()

	ax.plot(x_grid, g_pdf * scale_g, color="blue", lw=2,
			label="ground Gaussian")
	ax.plot(x_grid, e_pdf * scale_e, color="red", lw=2,
			label="excited Gaussian")

	# vertical markers
	ax.axvline(means[ground_idx], color="blue", ls="--")
	ax.axvline(means[excited_idx], color="red", ls="--")
	ax.axvline(thresh, color="black", ls=":",
			   label=f"threshold = {thresh:.2f}")

	ax.set_title(f"Q{QubitIndex + 1}")
	ax.set_xlabel("I'  (rotated)")
	ax.set_ylabel("Counts")
	ax.yaxis.set_major_locator(MaxNLocator(integer=True))
	ax.legend(frameon=False)
	fig.tight_layout()
	if suptitle is None:
		fig.suptitle('Single-Shot-Fidelity Measurement: ge threshold', fontsize=24)
	else:
		fig.suptitle(suptitle, fontsize=24)

	fname = os.path.join(plotting_path, f"Q{QubitIndex + 1}_midpoint_fit_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.png")
	fig.savefig(fname, dpi=figure_quality)
	plt.close(fig)

	print('Plots saved to:', plotting_path)


def plot_ssf_histogram(ig, qg, ie, qe, cfg, outerFolder=None, qubit_index=0, round_num=0, expt_name="ss_repeat_meas", plot=True, fig_quality=100, fig_filename=None, suptitle = None):
	"""
	Plot g-e single-shot fidelity (SSF) histogram from IQ data.

	This function creates three subplots:
	  1. Unrotated IQ scatter plot for ground (g) and excited (e) states.
	  2. Rotated IQ scatter plot, computed using the rotation angle that aligns the blobs along the I-axis.
	  3. A histogram of the rotated I data for both states with the fidelity computed from the
		 cumulative histogram contrast.

	Parameters
	----------
	ig : array-like
		I data for the ground state.
	qg : array-like
		Q data for the ground state.
	ie : array-like
		I data for the excited state.
	qe : array-like
		Q data for the excited state.
	cfg : dict
		Configuration dictionary. Must include key "steps" for histogram bin calculation.
	outerFolder : str or None, optional
		Top-level directory in which to save the figure. If None, the figure is not saved.
	qubit_index : int, optional
		Qubit index used in naming the saved figure (default is 0).
	round_num : int, optional
		Experiment round number used in naming the saved figure (default is 0).
	expt_name : str, optional
		Experiment name used in naming the saved figure (default is "ss_repeat_meas").
	plot : bool, optional
		If True, the plots are generated and the figure is saved; if False, only the computations are done.
	fig_quality : int, optional
		DPI used when saving the figure (default is 100).
	fig_filename : str or None, optional
		If provided, this filename is used to save the figure (overrides generated filename).

	Returns
	-------
	tuple
		(fid, threshold, theta, ig_new, ie_new) where:
		  fid : float
			  Computed fidelity from the histogram contrast.
		  threshold : float
			  I value corresponding to the maximum contrast.
		  theta : float
			  Rotation angle (in radians) used to align the IQ data.
		  ig_new : array-like
			  Rotated I data for the ground state.
		  ie_new : array-like
			  Rotated I data for the excited state.
	"""
	if suptitle is not None and not isinstance(suptitle, str):
		raise TypeError("'title' must be a string if provided.")

	ig = np.asarray(ig)
	qg = np.asarray(qg)
	ie = np.asarray(ie)
	qe = np.asarray(qe)

	# Determine the number of bins for the histogram.
	numbins = round(math.sqrt(float(cfg['Readout_Optimization']["steps"])))

	# Compute medians for the unrotated data.
	xg, yg = np.median(ig), np.median(qg)
	xe, ye = np.median(ie), np.median(qe)

	if plot:
		fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 4))
		fig.tight_layout()

		if suptitle is None:
			fig.suptitle('ge Single-Shot-Fidelity Measurement', fontsize=24)
		else:
			fig.suptitle(suptitle, fontsize=24)

		# Plot unrotated IQ data.
		axs[0].scatter(ig, qg, label='g', marker='*', color='b')
		axs[0].scatter(ie, qe, label='e', marker='*', color='r')
		axs[0].scatter(xg, yg, marker='o', color='k')
		axs[0].scatter(xe, ye, marker='o', color='k')
		axs[0].set_xlabel('I (a.u.)')
		axs[0].set_ylabel('Q (a.u.)')
		axs[0].legend(loc='upper right')
		axs[0].set_title('Unrotated')
		axs[0].axis('equal')

	# Compute the rotation angle to align the two blobs.
	theta = -np.arctan2((ye - yg), (xe - xg))

	# Rotate the IQ data.
	ig_new = ig * np.cos(theta) - qg * np.sin(theta)
	qg_new = ig * np.sin(theta) + qg * np.cos(theta)
	ie_new = ie * np.cos(theta) - qe * np.sin(theta)
	qe_new = ie * np.sin(theta) + qe * np.cos(theta)

	# Compute new medians for the rotated data.
	xg_new, yg_new = np.median(ig_new), np.median(qg_new)
	xe_new, ye_new = np.median(ie_new), np.median(qe_new)

	# Define I-axis limits for the histogram.
	xlims = [np.min(ig_new), np.max(ie_new)]

	if plot:
		# Plot rotated IQ data.
		axs[1].scatter(ig_new, qg_new, label='g', marker='*', color='b')
		axs[1].scatter(ie_new, qe_new, label='e', marker='*', color='r')
		axs[1].scatter(xg_new, yg_new, marker='o', color='k')
		axs[1].scatter(xe_new, ye_new, marker='o', color='k')
		axs[1].set_xlabel('I (a.u.)')
		axs[1].legend(loc='lower right')
		axs[1].set_title(f'Rotated Theta: {round(theta, 5)}')
		axs[1].axis('equal')

		# Plot histogram of rotated I data.
		ng, binsg, _ = axs[2].hist(ig_new, bins=numbins, range=xlims, color='b', label='g', alpha=0.5)
		ne, binse, _ = axs[2].hist(ie_new, bins=numbins, range=xlims, color='r', label='e', alpha=0.5)
		axs[2].set_xlabel('I (a.u.)')
	else:
		ng, binsg = np.histogram(ig_new, bins=numbins, range=xlims)
		ne, binse = np.histogram(ie_new, bins=numbins, range=xlims)

	#Compute fidelity from the overlap of cumulative histograms.
	contrast = np.abs((np.cumsum(ng) - np.cumsum(ne)) / (0.5 * np.sum(ng) + 0.5 * np.sum(ne)))
	tind = contrast.argmax()
	threshold = binsg[tind]
	fid = contrast[tind]

	if plot:
		# Update the histogram subplot title with fidelity.
		axs[2].set_title(f"Fidelity = {fid * 100:.2f}%")
		# Save the figure if an outerFolder is provided.
		if outerFolder is not None:
			os.makedirs(outerFolder, exist_ok=True)
			outerFolder_expt = os.path.join(outerFolder, "ss_ge")
			os.makedirs(outerFolder_expt, exist_ok=True)
			outerFolder_expt = os.path.join(outerFolder_expt, "Q" + str(qubit_index + 1))
			os.makedirs(outerFolder_expt, exist_ok=True)
			now = datetime.datetime.now()
			formatted_datetime = now.strftime(DATETIME_FMT)
			file_name = os.path.join(outerFolder_expt,
									 f"R_{round_num}_Q_{qubit_index + 1}_{formatted_datetime}_{expt_name}.png")
			if fig_filename is not None:
				file_name = os.path.join(outerFolder_expt, fig_filename)
			fig.savefig(file_name, dpi=fig_quality, bbox_inches='tight')
			plt.close(fig)

	return fid, threshold, theta, ig_new, ie_new


def plot_single_shot(iq_list_g, iq_list_e, qubit_index, round_num, outerFolder, verbose=True, logger=None, config=None, save_figs=False, fig_quality=100, suptitle=None):
	I_g = iq_list_g[qubit_index][0].T[0]
	Q_g = iq_list_g[qubit_index][0].T[1]
	I_e = iq_list_e[qubit_index][0].T[0]
	Q_e = iq_list_e[qubit_index][0].T[1]

	fid, threshold, angle, ig_new, ie_new = hist_ssf(qubit_index, round_num, outerFolder, data=[I_g, Q_g, I_e, Q_e], cfg=config, plot=save_figs,  fig_quality=fig_quality, suptitle=suptitle)
	if verbose: print('Optimal g-e fidelity after rotation = %.3f' % fid)
	if verbose: print('Optimal g-e angle after rotation = %f' % angle)
	logger.info('Optimal g-e fidelity after rotation = %.3f' % fid)
	logger.info('Optimal g-e angle after rotation = %f' % angle)
	return fid, angle

def plot_single_shot_gefh(iq_list_g, iq_list_e, iq_list_f, iq_list_h, qubit_index, outerFolder, round_num, verbose=True, logger=None, config=None, save_figs=False, fig_quality=100, suptitle=None):
	I_g = iq_list_g[qubit_index][0].T[0]
	Q_g = iq_list_g[qubit_index][0].T[1]
	I_e = iq_list_e[qubit_index][0].T[0]
	Q_e = iq_list_e[qubit_index][0].T[1]
	I_f = iq_list_f[qubit_index][0].T[0]
	Q_f = iq_list_f[qubit_index][0].T[1]
	I_h = iq_list_h[qubit_index][0].T[0]
	Q_h = iq_list_h[qubit_index][0].T[1]


	fid_ge, fid_ef, fid_fh, threshold_ge, threshold_ef, threshold_fh, theta_ge, theta_ef, theta_fh, ig_new, ie_new, ie_new_ef, if_new_ef, if_new_fh, ih_new_fh = hist_ssf_gefh(qubit_index, outerFolder, round_num, data=[I_g, Q_g, I_e, Q_e, I_f, Q_f, I_h, Q_h], cfg=config, plot=save_figs,  fig_quality=fig_quality, suptitle=suptitle)
	if verbose: print('Optimal g-e fidelity after rotation = %.3f' % fid_ge)
	if verbose: print('Optimal g-e angle after rotation = %f' % theta_ge)
	logger.info('Optimal g-e fidelity after rotation = %.3f' % fid_ge)
	logger.info('Optimal g-e angle after rotation = %f' % theta_ge)

	if verbose: print('Optimal e-f fidelity after rotation = %.3f' % fid_ef)
	if verbose: print('Optimal e-f angle after rotation = %f' % theta_ef)
	logger.info('Optimal e-f fidelity after rotation = %.3f' % fid_ef)
	logger.info('Optimal e-f angle after rotation = %f' % theta_ef)

	if verbose: print('Optimal f-h fidelity after rotation = %.3f' % fid_fh)
	if verbose: print('Optimal f-h angle after rotation = %f' % theta_fh)
	logger.info('Optimal f-h fidelity after rotation = %.3f' % fid_fh)
	logger.info('Optimal f-h angle after rotation = %f' % theta_fh)

	return fid_ge, fid_ef, fid_fh, theta_ge, theta_ef, theta_fh


def hist_ssf(QubitIndex, round_num, outerFolder, data=None, cfg=None, plot=True,  fig_quality = 100, suptitle=None):
	if suptitle is not None and not isinstance(suptitle, str):
		raise TypeError("'title' must be a string if provided.")
	ig = data[0]
	qg = data[1]
	ie = data[2]
	qe = data[3]

	numbins = round(math.sqrt(float(cfg["steps"])))

	xg, yg = np.median(ig), np.median(qg)
	xe, ye = np.median(ie), np.median(qe)

	if plot == True:
		fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(16, 4))
		fig.tight_layout()

		if suptitle is None:
			fig.suptitle('ge Single-Shot-Fidelity Measurement', fontsize=24)
		else:
			fig.suptitle(suptitle, fontsize=24)

		axs[0].scatter(ig, qg, label='g', color='b', marker='*')
		axs[0].scatter(ie, qe, label='e', color='r', marker='*')
		axs[0].scatter(xg, yg, color='k', marker='o')
		axs[0].scatter(xe, ye, color='k', marker='o')
		axs[0].set_xlabel('I (a.u.)')
		axs[0].set_ylabel('Q (a.u.)')
		axs[0].legend(loc='upper right')
		axs[0].set_title('Unrotated')
		axs[0].axis('equal')
	"""Compute the rotation angle"""
	theta = -np.arctan2((ye - yg), (xe - xg))
	"""Rotate the IQ data"""
	ig_new = ig * np.cos(theta) - qg * np.sin(theta)
	qg_new = ig * np.sin(theta) + qg * np.cos(theta)
	ie_new = ie * np.cos(theta) - qe * np.sin(theta)
	qe_new = ie * np.sin(theta) + qe * np.cos(theta)

	"""New means of each blob"""
	xg, yg = np.median(ig_new), np.median(qg_new)
	xe, ye = np.median(ie_new), np.median(qe_new)

	# print(xg, xe)
	#xlims = [xg - ran, xg + ran]
	xlims = [np.min(ig_new), np.max(ie_new)]

	if plot == True:
		axs[1].scatter(ig_new, qg_new, label='g', color='b', marker='*')
		axs[1].scatter(ie_new, qe_new, label='e', color='r', marker='*')
		axs[1].scatter(xg, yg, color='k', marker='o')
		axs[1].scatter(xe, ye, color='k', marker='o')
		axs[1].set_xlabel('I (a.u.)')
		axs[1].legend(loc='lower right')
		axs[1].set_title(f'Rotated Theta:{round(theta, 5)}')
		axs[1].axis('equal')

		"""X and Y ranges for histogram"""
		ng, binsg, pg = axs[2].hist(ig_new, bins=numbins, range=xlims, color='b', label='g', alpha=0.5)
		ne, binse, pe = axs[2].hist(ie_new, bins=numbins, range=xlims, color='r', label='e', alpha=0.5)

		axs[2].set_xlabel("I'(a.u.)")
	else:
		ng, binsg = np.histogram(ig_new, bins=numbins, range=xlims)
		ne, binse = np.histogram(ie_new, bins=numbins, range=xlims)

	"""Compute the fidelity using overlap of the histograms"""
	contrast = np.abs(((np.cumsum(ng) - np.cumsum(ne)) / (0.5 * ng.sum() + 0.5 * ne.sum())))
	tind = contrast.argmax()
	threshold = binsg[tind]
	fid = contrast[tind]
	axs[2].set_title(f"Fidelity = {fid * 100:.2f}%")


	if plot == True:
		os.makedirs(outerFolder, exist_ok=True)
		outerFolder_expt = os.path.join(outerFolder, "ss_ge")
		os.makedirs(outerFolder_expt, exist_ok=True)
		outerFolder_expt = os.path.join(outerFolder_expt, "Q" + str(QubitIndex + 1))
		os.makedirs(outerFolder_expt, exist_ok=True)
		now = datetime.datetime.now()
		formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
		file_name = os.path.join(outerFolder_expt,f"R_{round_num}_" + f"Q{QubitIndex + 1}_" + f"{formatted_datetime}_ss_ge.png")

		axs[2].set_title(f"ge Fidelity = {fid * 100:.2f}%")
		fig.savefig(file_name,  dpi=fig_quality, bbox_inches='tight')
		plt.close(fig)

	return fid, threshold, theta, ig_new, ie_new

def hist_ssf_gefh(QubitIndex, outerFolder, round_num, data=None, cfg=None, plot=True,  fig_quality = 100, suptitle = None):
	if suptitle is not None and not isinstance(suptitle, str):
		raise TypeError("'title' must be a string if provided.")

	ig = data[0]
	qg = data[1]
	ie = data[2]
	qe = data[3]
	i_f = data[4]
	qf = data[5]
	ih = data[6]
	qh = data[7]

	numbins = round(math.sqrt(float(cfg["steps"])))

	xg, yg = np.median(ig), np.median(qg)
	xe, ye = np.median(ie), np.median(qe)
	xf, yf = np.median(i_f), np.median(qf)
	xh, yh = np.median(ih), np.median(qh)

	if plot == True:
		fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(16, 9))
		fig.tight_layout()

		if suptitle is None:
			fig.suptitle('gefh Single-Shot-Fidelity Measurement', fontsize=24)
		else:
			fig.suptitle(suptitle, fontsize=24)

		axs[0,0].scatter(ig, qg, label='g', color='b', marker='*', alpha=0.3)
		axs[0,0].scatter(ie, qe, label='e', color='r', marker='*', alpha=0.3)
		axs[0,0].scatter(i_f, qf, label='f', color='g', marker='*', alpha=0.3)
		axs[0,0].scatter(ih, qh, label='h', color='orange', marker='*', alpha=0.3)
		axs[0,0].scatter(xg, yg, color='k', marker='o')
		axs[0,0].scatter(xe, ye, color='k', marker='o')
		axs[0,0].scatter(xf, yf, color='k', marker='o')
		axs[0,0].scatter(xh, yh, color='k', marker='o')
		axs[0,0].set_xlabel('I (a.u.)')
		axs[0,0].set_ylabel('Q (a.u.)')
		axs[0,0].legend(loc='upper right')
		axs[0,0].set_title('Unrotated')
		axs[0,0].axis('equal')
	"""Compute the rotation angle"""
	theta_ge = -np.arctan2((ye - yg), (xe - xg))
	theta_ef = -np.arctan2((yf - ye), (xf - xe))
	theta_fh = -np.arctan2((yh - yf), (xh - xf))
	"""Rotate the g,e IQ data"""
	ig_new = ig * np.cos(theta_ge) - qg * np.sin(theta_ge)
	qg_new = ig * np.sin(theta_ge) + qg * np.cos(theta_ge)
	ie_new = ie * np.cos(theta_ge) - qe * np.sin(theta_ge)
	qe_new = ie * np.sin(theta_ge) + qe * np.cos(theta_ge)
	"""Rotate the e,f IQ data"""
	ie_new_ef = ie * np.cos(theta_ef) - qe * np.sin(theta_ef)
	qe_new_ef = ie * np.sin(theta_ef) + qe * np.cos(theta_ef)
	if_new_ef = i_f * np.cos(theta_ef) - qf * np.sin(theta_ef)
	qf_new_ef = i_f * np.sin(theta_ef) + qf * np.cos(theta_ef)
	"""Rotate the f,h IQ data"""
	if_new_fh = i_f * np.cos(theta_fh) - qf * np.sin(theta_fh)
	qf_new_fh = i_f * np.sin(theta_fh) + qf * np.cos(theta_fh)
	ih_new = ih * np.cos(theta_fh) - qh * np.sin(theta_fh)
	qh_new = ih * np.sin(theta_fh) + qh * np.cos(theta_fh)

	"""New means of each blob"""
	xg, yg = np.median(ig_new), np.median(qg_new)
	xe, ye = np.median(ie_new), np.median(qe_new)
	xe_ef, ye_ef = np.median(ie_new_ef), np.median(qe_new_ef)
	xf_ef, yf_ef = np.median(if_new_ef), np.median(qf_new_ef)
	xf_fh, yf_fh = np.median(if_new_fh), np.median(qf_new_fh)
	xh, yh = np.median(ih_new), np.median(qh_new)

	# print(xg, xe)
	#xlims = [xg - ran, xg + ran]
	xlims = [np.min(ig_new), np.max(ie_new)]
	xlims_ef = [np.min(ie_new_ef), np.max(if_new_ef)]
	xlims_fh = [np.min(if_new_fh), np.max(ih_new)]

	if plot == True:
		#### Plot g and e rotated by theta_ge AND e and f rotated by theta_ef #####
		axs[0,1].scatter(ig_new, qg_new, label='g_ge_rotated', color='b', marker='*', alpha=0.3)
		axs[0,1].scatter(ie_new, qe_new, label='e_ge_rotated', color='r', marker='*', alpha=0.3)
		axs[0,1].scatter(if_new_ef, qf_new_ef, label='f_ef-rotated', color='g', marker='*', alpha=0.3)
		# ax0,s,0].scatter(ih_new, qh_new, label='h', color='r', marker='*')
		axs[0,1].scatter(xg, yg, color='k', marker='o')
		axs[0,1].scatter(xe, ye, color='k', marker='o')
		axs[0,1].scatter(xf_ef, yf_ef, color='k', marker='o')
		# ax0,s,0].scatter(xh, yh, color='k', marker='o')
		axs[0,1].set_xlabel('I (a.u.)')
		axs[0,1].legend(loc='lower right')
		axs[0,1].set_title(f'g and e rotated by theta_ge={round(theta_ge, 5)} AND\n f rotated by theta_ef={round(theta_ef, 5)}')
		axs[0,1].axis('equal')

        # #### Plot e and f rotated by theta_ef #####
  #       axs[0,1].scatter(ie_new_ef, qe_new_ef, label='e_ef_rotate', color='r', marker='*')
		# axs[0,1].scatter(if_new_ef, qf_new_ef, label='f_ef-rotate', color='b', marker='*')
  #       # axs[1,0].scatter(ih_new, qh_new, label='h', color='r', marker='*')
  #       # axs[1,0].scatter(xg, yg, color='k', marker='o')
  #       axs[0,1].scatter(xe_ef, ye_ef, color='k', marker='o')
		# axs[0,1].scatter(xf_ef, yf_ef, color='k', marker='o')
  #       # axs[1,0].scatter(xh, yh, color='k', marker='o')
  #       axs[0,1].set_xlabel('I (a.u.)')
  #       axs[0,1].legend(loc='lower right')
  #       axs[0,1].set_title(f'Rotated Theta:{round(theta, 5)}')
  #       axs[0,1].axis('equal')

		#### Plot f and h rotated by theta_fh #####
		axs[1,0].scatter(if_new_fh, qf_new_fh, label='f_fh_rotate', color='g', marker='*', alpha=0.3)
		axs[1,0].scatter(ih_new, qh_new, label='h_fh-rotate', color='orange', marker='*', alpha=0.3)
		# axs[1,0].scatter(ih_new, qh_new, label='h', color='r', marker='*')
		# axs[1,0].scatter(xg, yg, color='k', marker='o')
		axs[1,0].scatter(xf_fh, yf_fh, color='k', marker='o')
		axs[1,0].scatter(xh, yh, color='k', marker='o')
		# axs[1,0].scatter(xh, yh, color='k', marker='o')
		axs[1,0].set_xlabel('I (a.u.)')
		axs[1,0].legend(loc='lower right')
		axs[1,0].set_title(f'f and h rotated by theta_fh={round(theta_fh, 5)}')
		axs[1,0].axis('equal')

		"""X and Y ranges for histogram"""
		#### Plot the theta_ge rotated g and e #########
		ng, binsg, pg = axs[0,2].hist(ig_new, bins=numbins, range=xlims, color='b', label='g', alpha=0.5)
		ne, binse, pe = axs[0,2].hist(ie_new, bins=numbins, range=xlims, color='r', label='e', alpha=0.5)

		#### Plot the theta_ef rotated e and f #########
		ne_ef, binse_ef, pe_ef = axs[1,1].hist(ie_new_ef, bins=numbins, range=xlims_ef, color='g', label='e', alpha=0.5)
		nf, binsf, pf = axs[1,1].hist(if_new_ef, bins=numbins, range=xlims_ef, color='orange', label='f', alpha=0.5)

		#### Plot the theta_fh rotated f and h #########
		nf_fh, binsf_fh, pf_fh = axs[1,2].hist(if_new_ef, bins=numbins, range=xlims_ef, color='g', label='f', alpha=0.5)
		nh, binsh, ph = axs[1,2].hist(ih_new, bins=numbins, range=xlims_fh, color='orange', label='h', alpha=0.5)

		axs[2,0].set_xlabel('I(a.u.)')
	else:
		ng, binsg = np.histogram(ig_new, bins=numbins, range=xlims)
		ne, binse = np.histogram(ie_new, bins=numbins, range=xlims)

	"""Compute the fidelity using overlap of the histograms"""
	contrast_ge = np.abs(((np.cumsum(ng) - np.cumsum(ne)) / (0.5 * ng.sum() + 0.5 * ne.sum())))
	tind_ge = contrast_ge.argmax()
	threshold_ge = binsg[tind_ge]
	fid_ge = contrast_ge[tind_ge]
	"""Compute the fidelity using overlap of the histograms: ef"""
	contrast_ef = np.abs(((np.cumsum(ne_ef) - np.cumsum(nf)) / (0.5 * ne_ef.sum() + 0.5 * nf.sum())))
	tind_ef = contrast_ef.argmax()
	threshold_ef = binse_ef[tind_ef]
	fid_ef = contrast_ef[tind_ef]
	"""Compute the fidelity using overlap of the histograms: fh"""
	contrast_fh = np.abs(((np.cumsum(nf) - np.cumsum(nh)) / (0.5 * nf.sum() + 0.5 * nh.sum())))
	tind_fh = contrast_fh.argmax()
	threshold_fh = binsf_fh[tind_fh]
	fid_fh = contrast_fh[tind_fh]
	#axs[2].set_title(f"Fidelity = {fid * 100:.2f}%")


	if plot == True:
		os.makedirs(outerFolder, exist_ok=True)
		outerFolder_expt = os.path.join(outerFolder, "ss_gefh")
		os.makedirs(outerFolder_expt, exist_ok=True)
		outerFolder_expt = os.path.join(outerFolder_expt, "Q" + str(QubitIndex + 1))
		os.makedirs(outerFolder_expt, exist_ok=True)
		now = datetime.datetime.now()
		formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
		file_name = os.path.join(outerFolder_expt, f"R_{round_num}_" + f"Q_{QubitIndex + 1}_" + f"{formatted_datetime}_ss_gefh.png")

		axs[0,2].set_title(f"ge Fidelity = {fid_ge * 100:.2f}%")
		axs[1,1].set_title(f"ef Fidelity = {fid_ef * 100:.2f}%")
		axs[1,2].set_title(f"fh Fidelity = {fid_fh * 100:.2f}%")

		fig.savefig(file_name,  dpi=fig_quality, bbox_inches='tight')
		plt.close(fig)

	return fid_ge, fid_ef, fid_fh, threshold_ge, threshold_ef, threshold_fh, theta_ge, theta_ef, theta_fh, ig_new, ie_new, ie_new_ef, if_new_ef, if_new_fh, ih_new


def hist_ssf_gef(QubitIndex, outerFolder, round_num, data=None, cfg=None, plot=True,  fig_quality = 100, suptitle = None):
	ig = data[0]
	qg = data[1]
	ie = data[2]
	qe = data[3]
	i_f = data[4]
	qf = data[5]

	numbins = round(math.sqrt(float(cfg["steps"])))

	xg, yg = np.median(ig), np.median(qg)
	xe, ye = np.median(ie), np.median(qe)
	xf, yf = np.median(i_f), np.median(qf)

	if plot == True:
		fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(16, 9))
		fig.tight_layout()

		if suptitle is None:
			fig.suptitle('gefh Single-Shot-Fidelity Measurement', fontsize=24)
		else:
			fig.suptitle(suptitle, fontsize=24)

		axs[0, 0].scatter(ig, qg, label='g', color='b', marker='*', alpha=0.3)
		axs[0, 0].scatter(ie, qe, label='e', color='r', marker='*', alpha=0.3)
		axs[0, 0].scatter(i_f, qf, label='f', color='g', marker='*', alpha=0.3)
		axs[0, 0].scatter(xg, yg, color='k', marker='o')
		axs[0, 0].scatter(xe, ye, color='k', marker='o')
		axs[0, 0].scatter(xf, yf, color='k', marker='o')
		axs[0, 0].set_xlabel('I (a.u.)')
		axs[0, 0].set_ylabel('Q (a.u.)')
		axs[0, 0].legend(loc='upper right')
		axs[0, 0].set_title('Unrotated')
		axs[0, 0].axis('equal')
	"""Compute the rotation angle"""
	theta_ge = -np.arctan2((ye - yg), (xe - xg))
	theta_ef = -np.arctan2((yf - ye), (xf - xe))
	"""Rotate the g,e IQ data"""
	ig_new = ig * np.cos(theta_ge) - qg * np.sin(theta_ge)
	qg_new = ig * np.sin(theta_ge) + qg * np.cos(theta_ge)
	ie_new = ie * np.cos(theta_ge) - qe * np.sin(theta_ge)
	qe_new = ie * np.sin(theta_ge) + qe * np.cos(theta_ge)
	"""Rotate the e,f IQ data"""
	ie_new_ef = ie * np.cos(theta_ef) - qe * np.sin(theta_ef)
	qe_new_ef = ie * np.sin(theta_ef) + qe * np.cos(theta_ef)
	if_new_ef = i_f * np.cos(theta_ef) - qf * np.sin(theta_ef)
	qf_new_ef = i_f * np.sin(theta_ef) + qf * np.cos(theta_ef)

	"""New means of each blob"""
	xg, yg = np.median(ig_new), np.median(qg_new)
	xe, ye = np.median(ie_new), np.median(qe_new)
	xe_ef, ye_ef = np.median(ie_new_ef), np.median(qe_new_ef)
	xf_ef, yf_ef = np.median(if_new_ef), np.median(qf_new_ef)

	# print(xg, xe)
	# xlims = [xg - ran, xg + ran]
	xlims = [np.min(ig_new), np.max(ie_new)]
	xlims_ef = [np.min(ie_new_ef), np.max(if_new_ef)]

	if plot == True:
		#### Plot g and e rotated by theta_ge AND e and f rotated by theta_ef #####
		axs[0, 1].scatter(ig_new, qg_new, label='g_ge_rotated', color='b', marker='*', alpha=0.3)
		axs[0, 1].scatter(ie_new, qe_new, label='e_ge_rotated', color='r', marker='*', alpha=0.3)
		axs[0, 1].scatter(if_new_ef, qf_new_ef, label='f_ef-rotated', color='g', marker='*', alpha=0.3)
		axs[0, 1].scatter(xg, yg, color='k', marker='o')
		axs[0, 1].scatter(xe, ye, color='k', marker='o')
		axs[0, 1].scatter(xf_ef, yf_ef, color='k', marker='o')
		axs[0, 1].set_xlabel('I (a.u.)')
		axs[0, 1].legend(loc='lower right')
		axs[0, 1].set_title(
			f'g and e rotated by theta_ge={round(theta_ge, 5)} AND\n f rotated by theta_ef={round(theta_ef, 5)}')
		axs[0, 1].axis('equal')

		"""X and Y ranges for histogram"""
		#### Plot the theta_ge rotated g and e #########
		ng, binsg, pg = axs[0, 2].hist(ig_new, bins=numbins, range=xlims, color='b', label='g', alpha=0.5)
		ne, binse, pe = axs[0, 2].hist(ie_new, bins=numbins, range=xlims, color='r', label='e', alpha=0.5)

		#### Plot the theta_ef rotated e and f #########
		ne_ef, binse_ef, pe_ef = axs[1, 2].hist(ie_new_ef, bins=numbins, range=xlims_ef, color='r', label='e',
												alpha=0.5)
		nf, binsf, pf = axs[1, 2].hist(if_new_ef, bins=numbins, range=xlims_ef, color='g', label='f', alpha=0.5)

		axs[2, 0].set_xlabel("I'(a.u.)")
	else:
		ng, binsg = np.histogram(ig_new, bins=numbins, range=xlims)
		ne, binse = np.histogram(ie_new, bins=numbins, range=xlims)

		ne_ef, binse_ef = np.histogram(ie_new_ef, bins=numbins, range=xlims_ef)
		nf, binsf = np.histogram(if_new_ef, bins=numbins, range=xlims_ef)

	"""Compute the fidelity using overlap of the histograms"""
	contrast_ge = np.abs(((np.cumsum(ng) - np.cumsum(ne)) / (0.5 * ng.sum() + 0.5 * ne.sum())))
	tind_ge = contrast_ge.argmax()
	threshold_ge = binsg[tind_ge]
	fid_ge = contrast_ge[tind_ge]
	"""Compute the fidelity using overlap of the histograms: ef"""
	contrast_ef = np.abs(((np.cumsum(ne_ef) - np.cumsum(nf)) / (0.5 * ne_ef.sum() + 0.5 * nf.sum())))
	tind_ef = contrast_ef.argmax()
	threshold_ef = binse_ef[tind_ef]
	fid_ef = contrast_ef[tind_ef]

	if plot == True:
		os.makedirs(outerFolder, exist_ok=True)
		outerFolder_expt = os.path.join(outerFolder, "ss_gef")
		os.makedirs(outerFolder_expt, exist_ok=True)
		outerFolder_expt = os.path.join(outerFolder_expt, "Q" + str(QubitIndex + 1))
		os.makedirs(outerFolder_expt, exist_ok=True)
		now = datetime.datetime.now()
		formatted_datetime = now.strftime("%Y-%m-%d_%H-%M-%S")
		file_name = os.path.join(outerFolder_expt,
								 f"R_{round_num}_" + f"Q_{QubitIndex + 1}_" + f"{formatted_datetime}_ss_gef.png")

		axs[0, 2].set_title(f"ge Fidelity = {fid_ge * 100:.2f}%")
		axs[1, 1].set_title(f"ef Fidelity = {fid_ef * 100:.2f}%")
		fig.savefig(file_name, dpi=fig_quality, bbox_inches='tight')
		plt.close(fig)

	return fid_ge, fid_ef, threshold_ge, threshold_ef, theta_ge, theta_ef, ig_new, ie_new, ie_new_ef, if_new_ef

def plot_single_shot_gef(iq_list_g, iq_list_e, iq_list_f, qubit_index, outerFolder, round_num, verbose=True, logger=None, config=None, save_figs=False, fig_quality=100, suptitle=None):
	I_g = iq_list_g[qubit_index][0].T[0]
	Q_g = iq_list_g[qubit_index][0].T[1]
	I_e = iq_list_e[qubit_index][0].T[0]
	Q_e = iq_list_e[qubit_index][0].T[1]
	I_f = iq_list_f[qubit_index][0].T[0]
	Q_f = iq_list_f[qubit_index][0].T[1]

	fid_ge, fid_ef, threshold_ge, threshold_ef, theta_ge, theta_ef, ig_new, ie_new, ie_new_ef, if_new_ef = hist_ssf_gef(
		qubit_index, outerFolder, round_num, data=[I_g, Q_g, I_e, Q_e, I_f, Q_f], cfg=config,
		plot=save_figs, fig_quality=fig_quality, suptitle=suptitle)
	if verbose: print('Optimal g-e fidelity after rotation = %.3f' % fid_ge)
	if verbose: print('Optimal g-e angle after rotation = %f' % theta_ge)
	logger.info('Optimal g-e fidelity after rotation = %.3f' % fid_ge)
	logger.info('Optimal g-e angle after rotation = %f' % theta_ge)

	if verbose: print('Optimal e-f fidelity after rotation = %.3f' % fid_ef)
	if verbose: print('Optimal e-f angle after rotation = %f' % theta_ef)
	logger.info('Optimal e-f fidelity after rotation = %.3f' % fid_ef)
	logger.info('Optimal e-f angle after rotation = %f' % theta_ef)

	return fid_ge, fid_ef, theta_ge, theta_ef