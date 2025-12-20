import numpy as np
import lmdb
import os
import struct

map_size = 15 * 1024 * 1024 * 1024
map_size_V = 2 * 1024 * 1024 * 1024

common_dir = 'D:/npy_dd/'
common_lmdb_path = 'D:/cdl_lmdb/'

PACK_FMT = '<if'
VAL_SIZE = struct.calcsize(PACK_FMT)

snr = 35
N1 = 8
N2 = 2

commit_every = 50000
chan_type_list = ['A', 'B', 'C', 'D', 'E']
DS_list_1 = [100, 300]
DS_list_2 = [30]
env_C = lmdb.open(
    common_lmdb_path + 'CDL_train',
    map_size=map_size,
    subdir=True,
    readonly=False,
    lock=True,
    readahead=False,
    writemap=True,
    map_async=True,
    meminit=False,
    max_readers=1024
)

txn = env_C.begin(write=True)
train_sample_cnt = 0
for type in chan_type_list:
    if type in ['A', 'B', 'C']:
        load_ds_list = DS_list_1
    else:
        load_ds_list = DS_list_2

    for ds in load_ds_list:
        npz_load_path = common_dir + 'SB_Eig_{}_{}_train.npy'.format(type, ds)
        Dat_load = np.load(npz_load_path)
        print(npz_load_path)
        Dat_num = Dat_load.shape[0]
        for slot_idx in range(Dat_num):
            for ly in range(4):
                key = f'{type}|{snr}|{ds}|{N1},{N2}|{slot_idx:06d}|{ly}'.encode('ascii')
                x = Dat_load[slot_idx, :, ly, :, :]
                v = x.astype(np.int16, copy=False).newbyteorder('<').tobytes(order='C')
                txn.put(key, v, overwrite=True)
                train_sample_cnt += 1
                if train_sample_cnt % commit_every == 0:
                    txn.commit()
                    txn = env_C.begin(write=True)
                    print(f'Train sample, Type: {type}, DS: {ds}, slot: {slot_idx}')
                    print(f'Sample num: {train_sample_cnt}')
txn.commit()
env_C.sync()
env_C.close()
del Dat_load, env_C, txn

env_V = lmdb.open(
    common_lmdb_path + 'CDL_valid',
    map_size=map_size_V,
    subdir=True,
    readonly=False,
    lock=True,
    readahead=False,
    writemap=True,
    map_async=True,
    meminit=False,
    max_readers=1024
)

txn = env_V.begin(write=True)
valid_sample_cnt = 0
for type in chan_type_list:
    if type in ['A', 'B', 'C']:
        load_ds_list = DS_list_1
    else:
        load_ds_list = DS_list_2

    for ds in load_ds_list:
        npz_load_path = common_dir + 'SB_Eig_{}_{}_valid.npy'.format(type, ds)
        Dat_load = np.load(npz_load_path)
        print(npz_load_path)
        Dat_num = Dat_load.shape[0]
        for slot_idx in range(Dat_num):
            for ly in range(4):
                key = f'{type}|{snr}|{ds}|{N1},{N2}|{slot_idx:06d}|{ly}'.encode('ascii')
                x = Dat_load[slot_idx, :, ly, :, :]
                v = x.astype(np.int16, copy=False).newbyteorder('<').tobytes(order='C')
                txn.put(key, v, overwrite=True)
                valid_sample_cnt += 1
                if valid_sample_cnt % commit_every == 0:
                    txn.commit()
                    txn = env_V.begin(write=True)
                    print(f'Valid sample, Type: {type}, DS: {ds}, slot: {slot_idx}')
                    print(f'Sample num: {valid_sample_cnt}')
txn.commit()
env_V.sync()
env_V.close()
del Dat_load, env_V, txn

env_T = lmdb.open(
    common_lmdb_path + 'CDL_test',
    map_size=map_size_V,
    subdir=True,
    readonly=False,
    lock=True,
    readahead=False,
    writemap=True,
    map_async=True,
    meminit=False,
    max_readers=1024
)


txn = env_T.begin(write=True)
test_sample_cnt = 0
for type in chan_type_list:
    if type in ['A', 'B', 'C']:
        load_ds_list = DS_list_1
    else:
        load_ds_list = DS_list_2

    for ds in load_ds_list:
        npz_load_path = common_dir + 'SB_Eig_{}_{}_test.npy'.format(type, ds)
        Dat_load = np.load(npz_load_path)
        print(npz_load_path)
        Dat_num = Dat_load.shape[0]
        for slot_idx in range(Dat_num):
            for ly in range(4):
                key = f'{type}|{snr}|{ds}|{N1},{N2}|{slot_idx:06d}|{ly}'.encode('ascii')
                x = Dat_load[slot_idx, :, ly, :, :]
                v = x.astype(np.int16, copy=False).newbyteorder('<').tobytes(order='C')
                txn.put(key, v, overwrite=True)
                test_sample_cnt += 1
                if test_sample_cnt % commit_every == 0:
                    txn.commit()
                    txn = env_T.begin(write=True)
                    print(f'Test sample, Type: {type}, DS: {ds}, slot: {slot_idx}')
                    print(f'Sample num: {test_sample_cnt}')
txn.commit()
env_T.sync()
env_T.close()
del Dat_load, env_T, txn