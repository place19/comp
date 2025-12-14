import os
import numpy as np

list_1 = os.listdir('C:/Users/c/Documents/MATLAB/cdl_channel_gen/npy_files')
list_2 = os.listdir('D:/CDL_npy')
file_list = []
file_list.extend(list_1)
file_list.extend(list_2)

dir_1 = 'D:/CDL_npy/'
dir_2 = 'C:/Users/c/Documents/MATLAB/cdl_channel_gen/npy_files/'
save_dir = 'D:/npy_dd/'

type_list = ['A', 'B', 'C', 'D', 'E']
ds_list_1 = [100, 300]
ds_list_2 = [30]
SB_idx = np.arange(0, 273, 16)

for type in type_list:
    if type in ['A', 'B', 'C']:
        load_ds = ds_list_1
    else:
        load_ds = ds_list_2
    for ds in load_ds:
        train_dat = np.zeros([80000, 18, 4, 32, 2], dtype=np.int16)
        valid_dat = np.zeros([10000, 18, 4, 32, 2], dtype=np.int16)
        test_dat = np.zeros([10000, 18, 4, 32, 2], dtype=np.int16)
        for i in range(10):
            if i < 5:
                npy_dir = dir_1
            else:
                npy_dir = dir_2
            npy_path = npy_dir + f'cdl_CDL_{type}_DS{ds}ns_chunk{i+1}_of_10.npy'
            dat = np.load(npy_path) # Shape: (10000, 273, 4, 32, 2)
            SB_dat = dat[:, SB_idx, :, :, :]
            if i < 8:
                train_dat[i*10000:(i+1)*10000, :, :, :, :] = SB_dat
            elif i == 8:
                valid_dat = SB_dat
            else:
                test_dat = SB_dat
        np.save(save_dir + 'SB_Eig_{}_{}_train.npy'.format(type, ds), train_dat)
        np.save(save_dir + 'SB_Eig_{}_{}_valid.npy'.format(type, ds), valid_dat)
        np.save(save_dir + 'SB_Eig_{}_{}_test.npy'.format(type, ds), test_dat)
        del train_dat, valid_dat, test_dat, dat, SB_dat



