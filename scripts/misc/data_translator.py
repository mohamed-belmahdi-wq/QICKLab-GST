import os, path

from qicklab import utils as qutils
from qicklab import datahandling as qdata

if __name__ == "__main__":

    ## Define the path to the old format data file
    in_file_path = "/path/to/input/data/"
    in_file_name = "file.h5"

    ## Define what type of data you're looking for
    target_field = 'QSpec'

    if target_field not in ["Res", "rspec_jcrun7", "timestream_jcrun7", "QSpec", "Ext_QSpec", "Rabi", "SS", "T1", "T2", "T2E", "stark2D", "starkSpec", "RabiPopMeas", "FastRelEx"]:
        raise ValueError(target_field+" is not a valid data field.")

    ## Load the data file (in old format) into a dictionary
    in_file = os.path.join(in_file_path, in_file_name)
    indata_old = qdata.load_h5_data(in_file, target_field)

    ## Write the loaded data into a new file (in new format)
    out_file = qdata.save_to_h5(indata_old, target_field, target_field, batch_num=0, save_r=1)

    ## Load the data file (in new format) into a dictionary
    indata_new = qdata.load_h5_data(out_file, target_field)

    


