import os
import numpy as np
import torch
import json
import lmdb
from src.utils.utils import _get
from bisect import bisect_right

class CSIDataset(torch.utils.data.Dataset):
    def __init__(self, lmdb_path, groups, prefix, max_SB=19, max_port=32, input_shape='TF'):
        self.lmdb_path = lmdb_path
        self.groups = groups
        self.prefix = prefix
        self.env = None
        self.max_SB = max_SB
        self.max_port = max_port
        self.input_shape = input_shape
        # self._load_key_()

    def _ensure_env(self):
        if self.env is None:
            self.env = lmdb.open(
                self.lmdb_path,
                subdir=os.path.isdir(self.lmdb_path),
                readonly=True,
                lock=False,
                readahead=False,
                max_readers=2048,
                meminit=False
            )

    def __getstate__(self):
        state = self.__dict__.copy()
        state['env'] = None
        return state

    def _load_key_(self):
        self._ensure_env()
        key = []
        with self.env.begin(write=False) as txn:
            with txn.cursor() as cur:
                for k, _ in cur:
                    if k.startswith(b"__"):
                        continue
                    key.append(k)

    def __len__(self):
        return self.prefix[-1]

    def __getitem__(self, idx):
        self._ensure_env()

        gi = bisect_right(self.prefix, idx)
        base = self.prefix[gi-1] if gi > 0 else 0
        local = idx - base  # 0..nslot-1
        t, snr, ds, N1, N2, layer, nslot = self.groups[gi]
        slot_idx = local
        target_snr = 35

        key = f'{t}|{snr}|{ds}|{N1},{N2}|{slot_idx:06d}|{layer}'
        target_key = f'{t}|{target_snr}|{ds}|{N1},{N2}|{slot_idx:06d}|{layer}'

        key = key.encode('ascii')
        target_key = target_key.encode('ascii')
        with self.env.begin(write=False, buffers=True) as txn:
            buf = txn.get(key)
            target_buf = txn.get(target_key)

            if buf is None:
                raise KeyError(f'missing key {key!r}')
            if target_buf is None:
                raise KeyError(f'missing key {target_key!r}')
            
            arr = np.frombuffer(buf, dtype='<i2').reshape([18, 32, 2])
            arr = arr.copy()
            arr_normalized = np.floor(arr.astype(np.float32) / 4) / 128

            arr_target = np.frombuffer(target_buf, dtype='<i2').reshape([18, 32, 2])
            arr_target = arr_target.copy()
            arr_target_normalized = np.floor(arr_target.astype(np.float32) / 4) / 128

            arr_target_pad = np.zeros([self.max_SB, self.max_port, 2], dtype=np.float32)
            arr_target_pad[:18, :32, :] = arr_target_normalized

            sel_SB = np.arange(18)
            sel_port = np.arange(32)
            ### For TF ###
            if self.input_shape == 'TF':
                arr_sel = arr_normalized[sel_SB[:, None], sel_port[None, :], :]
                input_pad = np.zeros([self.max_SB, self.max_port, 2], dtype=np.float32)
                input_pad[sel_SB[:, None], sel_port[None, :], :] = arr_sel

                input_real = input_pad[:, :, 0]
                input_imag = input_pad[:, :, 1]
                input_concat = np.concatenate([input_imag, input_real], axis=1)

                # port_mask = torch.reshape(port_mask, [-1])

            ### For CNN ###
            if self.input_shape == 'CNN':
                arr_input = np.transpose(arr_normalized, [2, 0, 1]) # Shape: (2, 18, 32)
                input_concat = np.zeros([2, 19, 32], dtype=np.float32)
                input_concat[0, :18, :] = arr_input[1, :, :]
                input_concat[1, :18, :] = arr_input[0, :, :]

            SB_mask = torch.zeros(self.max_SB, dtype=torch.bool)
            SB_mask[sel_SB] = True

            port_mask = torch.zeros(self.max_port, dtype=torch.bool)
            port_mask[sel_port] = True

            data = torch.from_numpy(input_concat)
            target = torch.from_numpy(arr_target_pad)

        meta = {
            'type': t,
            'ds': ds,
            'N1': N1,
            'N2': N2,
            'input_snr': snr,
            'target_snr': target_snr,
            'slot_idx': slot_idx,
            'layer': layer,
        }
        return data, target, SB_mask, port_mask, meta

def build_key_group(cfg: dict, split: str) -> tuple[list[tuple], list]:
    meta_file_path = cfg['dataset']['meta_json_path']
    sel_data_meta = cfg['dataset'][split+'_dataset']

    with open(meta_file_path, 'r') as f:
        json_data = json.load(f)

    train_snr = cfg['dataset']['train_snr']
    train_N1N2 = cfg['dataset']['train_N1N2']
    data_snr = json_data['SNR']

    # Check SNR and N1N2 config in dataset
    for snr in train_snr:
        if snr not in data_snr:
            raise KeyError(f'missing SNR {snr!r}')
        
    data_N1N2 = json_data['N1N2']
    for N1N2 in train_N1N2:
        if N1N2 not in data_N1N2:
            raise KeyError(f'missing N1N2 {N1N2!r}')
        
    # Dataset key group generation
    groups = []
    for snr in train_snr:
        for N1N2 in train_N1N2:
            N1 = N1N2[0]
            N2 = N1N2[1]
            for sel_meta in sel_data_meta:
                type = sel_meta['channel']
                ds = sel_meta['DS']
                layer = sel_meta['layer']
                slot_num = json_data[type]['DS'+str(ds)][split]
                for ly in layer:
                    groups.append((type[-1], snr, ds, N1, N2, ly, slot_num))

    prefix = []
    s = 0
    for g in groups:
        s += g[-1] # nslot
        prefix.append(s)

    return groups, prefix

def build_dataloaders(cfg: dict, split: str, max_SB: int, max_port: int, input_shape :str):
    groups, prefix = build_key_group(cfg=cfg, split=split)
    dataset = CSIDataset(lmdb_path=cfg['dataset'][split+'_lmdb_path'], groups=groups, prefix=prefix, max_SB=max_SB, max_port=max_port, input_shape=input_shape)
    dataloader = data_loader_setup(dataset, cfg=cfg, split=split)
    return dataloader

def data_loader_setup(dataset: torch.utils.data.Dataset, cfg: dict, split: str) -> torch.utils.data.DataLoader:
    split_config = cfg['train_cfg'][split+'_dataloader']
    batch_size = _get(cfg=split_config, key='batch_size', default=32)
    shuffle = _get(cfg=split_config, key='shuffle', default=False)
    num_workers = _get(cfg=split_config, key='num_workers', default=1)
    pin_memory = _get(cfg=split_config, key='pin_memory', default=True)
    persistent_workers = _get(cfg=split_config, key='persistent_workers', default=False)
    prefetch_factor = _get(cfg=split_config, key='prefetch_factor', default=1)
    dataloader = torch.utils.data.DataLoader(dataset,
                                             batch_size=batch_size,
                                             shuffle=shuffle,
                                             num_workers=num_workers,
                                             pin_memory=pin_memory,
                                             persistent_workers=persistent_workers,
                                             prefetch_factor=prefetch_factor,
                                             drop_last=False)
    return dataloader
