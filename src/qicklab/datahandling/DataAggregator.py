"""
DataAggregator.py

This script finds saved HDF5 data files. It groups matching datasets together so you can run batch analysis on them.

Dependencies:
    - datafile_tools, datetime, numpy, os, time

Usage:
    Import the module and use the functions such as DataAggregator, find_all_datasets, run_analysis as needed.

Theme of this file:
This file handles reading/writing of data sets. If you want to add visualization, please go to src/qicklab/analysis/plotting. For hardware-level code, please go to src/qicklab/hardware.
"""

import os
import time
import numpy as np
from datetime import datetime

from ..utils.time_utils import DATETIME_FMT


class DataAggregator:
    """
    Discover timestamped datasets within one or more sub-studies and run batch analyses.

    Parameters
    ----------
    basepath : str or os.PathLike
        Root path containing sub-study folders (each sub-study contains timestamped datasets).
    substudy_list : str or list of str
        Sub-study name(s) under `basepath` to search. A single string is accepted.
    mindataset : str or None, optional
        Minimum dataset timestamp (inclusive) as a string formatted with `DATETIME_FMT`.
        If None, defaults to Jan 1, 2000 00:00:00.
    maxdataset : str or None, optional
        Maximum dataset timestamp (inclusive) as a string formatted with `DATETIME_FMT`.
        If None, defaults to Jan 1, 2100 00:00:00.

    Attributes
    ----------
    basepath : str
        Root path provided at initialization.
    substudy_list : list of str
        Normalized list of sub-studies to search.
    mindataset, maxdataset : str or None
        Original user-provided bounds (or None).
    mintimestamp, maxtimestamp : float
        Unix timestamps derived from `mindataset`/`maxdataset`.
    datasets : numpy.ndarray
        Populated by :meth:`find_all_datasets`: selected dataset IDs (folder names).
    datapaths : numpy.ndarray
        Populated by :meth:`find_all_datasets`: full paths corresponding to `datasets`.
    ndatasets : int
        Populated by :meth:`find_all_datasets`: number of datasets found.
    result : dict
        Populated by :meth:`run_analysis`: per-dataset analysis outputs.
    """

    def __init__(self, basepath, substudy_list, mindataset=None, maxdataset=None):
        self.basepath = basepath
        self.substudy_list = substudy_list
        self.mindataset = mindataset
        self.maxdataset = maxdataset
        self.mintimestamp = time.mktime(datetime(2000, 1, 1, 0, 0, 0).timetuple()) if self.mindataset is None else time.mktime(datetime.strptime(self.mindataset, DATETIME_FMT).timetuple())
        self.maxtimestamp = time.mktime(datetime(2100, 1, 1, 0, 0, 0).timetuple()) if self.maxdataset is None else time.mktime(datetime.strptime(self.maxdataset, DATETIME_FMT).timetuple())

    def find_all_datasets(self, skip_runs=[], verbose=False):
        """
        Discover dataset folders across sub-studies, filter by date range, and skip selected runs.

        Each sub-study directory under `basepath` is expected to contain subfolders named
        with timestamps that match `DATETIME_FMT`. This method aggregates all such folder
        names, sorts them, filters by the configured min/max dataset times, removes any
        in `skip_runs`, and stores the final list on the instance.

        Parameters
        ----------
        skip_runs : list of str, optional
            Dataset IDs (folder names) to exclude from the results.
        verbose : bool, optional
            If True, print progress and discovered paths.

        Returns
        -------
        tuple of numpy.ndarray
            (goodruns, goodpaths) where `goodruns` are dataset IDs and `goodpaths`
            are their corresponding absolute paths.

        Side Effects
        ------------
        Sets `self.datasets`, `self.datapaths`, and `self.ndatasets`.
        """
        alldata = {}

        ## Ensure the substudy_list is a list even if only a sigle substudy was provided
        runlistshape = np.shape(self.substudy_list)
        if len(runlistshape) == 0:
            self.substudy_list = [self.substudy_list]
        Nsubstudies = len(self.substudy_list)
        if verbose: print("Loading data for '{Nsubstudies} substudies:")

        ## Find the full paths to each substudy
        fullpaths = [os.path.join(self.basepath, substudy) for substudy in self.substudy_list]
        if verbose: [print(" - ", path) for path in fullpaths]

        ## Now for every substudy, find the total list of datasets contained
        runlist = []
        pathlist = []
        for path in fullpaths:

            ## Grab the dataset IDs in this substudy
            runlist += os.listdir(path)
            pathlist += [path] * len(os.listdir(path))

        sortidx = np.argsort(runlist)
        runlist = np.array(runlist)[sortidx]
        pathlist = np.array(pathlist)[sortidx]
        if verbose: print("Runs:", runlist)
        if verbose: print("Paths:", pathlist)

        ## Now get datetimes of everything for comparison
        run_ts = np.array([time.mktime(datetime.strptime(run, DATETIME_FMT).timetuple()) for run in runlist])
        run_idx = np.argwhere((run_ts >= self.mintimestamp) & (run_ts <= self.maxtimestamp))
        ## Have to de-dimensionalize the data, since this is making a list of single-item lists...
        goodruns = np.array([run[0] for run in runlist[run_idx]])
        goodpaths = np.array([path[0] for path in pathlist[run_idx]])

        ## Now remove the skipped runs >TODO< test this
        goodidxs = np.array([idx[0] for idx in np.argwhere([run not in skip_runs for run in goodruns])])
        goodruns = goodruns[goodidxs]
        goodpaths = goodpaths[goodidxs]

        ## Save the good runs and their respective paths
        self.datasets = goodruns
        self.datapaths = goodpaths
        self.ndatasets = len(goodruns)
        return goodruns, goodpaths

    def run_analysis(self, AnalysisClass, qubit_index, analysis_params={}, copy_keys=[], datasets=None, datapaths=None, verbose=False):
        """
        Run a per-dataset analysis across all discovered (or provided) datasets.

        For each dataset/path pair, an instance of `AnalysisClass` is constructed and
        used to load data and compute results. Selected fields from the loaded data
        can be copied into the final result via `copy_keys`. The collected results are
        also stored on the instance as `self.result`.

        Parameters
        ----------
        AnalysisClass : type
            Analysis class to instantiate per dataset. Must support:
              - `AnalysisClass(datapath, dataset, qubit_index, ana_params=...)`
              - `.load_all(verbose=False) -> dict`
              - `.run_analysis(verbose=False) -> dict`
              - `.cleanup(clear_results=True)`
        qubit_index : int
            Qubit index passed to the analysis constructor.
        analysis_params : dict, optional
            Mapping `{dataset_id: params_dict}`. If a dataset ID is present, its
            `params_dict` is passed as `ana_params=` to that dataset's AnalysisClass.
            Datasets not present receive `{}`.
        copy_keys : list of str, optional
            Keys to copy from the dictionary returned by `.load_all()` into the final
            per-dataset result under the same key name.
        datasets : sequence of str or None, optional
            Explicit list of dataset IDs to analyze. If None, uses `self.datasets`
            (must have been set by :meth:`find_all_datasets`).
        datapaths : sequence of str or None, optional
            Full paths corresponding to `datasets`. If None, uses `self.datapaths`.
        verbose : bool, optional
            If True, print progress during load and analysis.

        Returns
        -------
        dict
            A dictionary keyed by dataset ID, each value being the dict produced by
            `.run_analysis(...)` possibly augmented with any requested `copy_keys`.

        Raises
        ------
        Exception
            If `datasets` and `datapaths` are both provided but have different lengths.
        KeyError
            If required analysis parameters (none currently) were to be missing.

        Side Effects
        ------------
        Sets `self.result` to the returned dictionary.
        """
        ## Check the datasets and paths
        if (datasets is not None) and (datapaths is not None):
            if len(datasets) != len(datapaths):
                raise Exception("ERROR: provided datasets and datapaths are different lenghts.")
        else:  # At least one is None
            datasets = self.datasets
            datapaths = self.datapaths
            ndatasets = self.ndatasets

        ## Confirm the presence of required keys in analysis parameters
        required_keys = []
        optional_keys = ["folder", "name", "datagroup"]
        for req_key in required_keys:
            if req_key not in analysis_params.keys():
                raise KeyError("ERROR: required keys not found in analysis_params: " + ",".join(required_keys))

        ## Create a container for the results, one key per dataset
        ana_result = {dataset: {} for dataset in datasets}

        ## Now for each dataset, run the analysis
        for i, (dataset, datapath) in enumerate(zip(datasets, datapaths)):

            print("Working on dataset:", dataset)

            ## Now instantiate an analysis instance for this dataset
            anaClass = AnalysisClass(
                datapath,
                dataset,
                qubit_index,
                # folder = "study_data" if ("folder" not in analysis_params.keys()) else analysis_params["folder"],
                # expt_name = "study_data" if ("folder" not in analysis_params.keys()) else analysis_params["name"],
                # datagroup = "study_data" if ("folder" not in analysis_params.keys()) else analysis_params["datagroup"],
                ana_params={} if dataset not in analysis_params.keys() else analysis_params[dataset],
            )

            ## Load the required data for this analysis, and run it
            ana_data = anaClass.load_all(verbose=verbose)

            ana_result[dataset] = anaClass.run_analysis(verbose=verbose)

            ## Now copy any desired data fields from the analysis data into the analysis result output
            for key in copy_keys:
                if key not in ana_data.keys():
                    print("Warning: key '" + key + "' not found in analysis data, skipping.")
                    continue
                ana_result[dataset][key] = ana_data[key]

            ## Free some memory
            anaClass.cleanup(clear_results=True)
            del anaClass

        self.result = ana_result
        return ana_result
