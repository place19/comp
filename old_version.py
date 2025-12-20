import torch
import os
import random
import numpy as np
import lmdb

from src.scheduler.schedulers import WarmupCosine

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

seed = 9999
os.environ['PYTHONHASHSEED'] = str(seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class CSIDataset(torch.utils.data.Dataset):
    def __init__(self, lmdb_path, key_list, max_SB=19, max_port=32, input_shape='TF'):
        self.lmdb_path = lmdb_path
        self.env = None
        self.max_SB = max_SB
        self.max_port = max_port
        self.input_shape = input_shape
        self.key_list = key_list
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

    def __len__(self):
        return len(self.key_list)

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

    def __getitem__(self, idx):
        self._ensure_env()
        key = self.key_list[idx]
        key_split = key.split('|')
        target_key = key_split[0] + '|35|' + key_split[2] + '|' + key_split[3] + '|' + key_split[4] + '|' + key_split[5]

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

        return data, target


class SGCS_score(torch.nn.Module):
    def __init__(self, max_SB=19, max_port=32):
        super().__init__()
        self.max_SB = max_SB
        self.max_port = max_port

    def forward(self, Y_pred, Y, mode='mean'):
        Y_pred = Y_pred.float()
        Y = Y.float()
        orig_real = Y[:, :18, :, 0]  # (batch, SB, port, real/imag)
        orig_imag = Y[:, :18, :, 1]
        esti_real = Y_pred[:, :18, :, 0]
        esti_imag = Y_pred[:, :18, :, 1]

        inner_real = orig_real * esti_real + orig_imag * esti_imag
        inner_imag = orig_real * esti_imag - orig_imag * esti_real

        inner_prod_real = torch.sum(inner_real, dim=2)
        inner_prod_imag = torch.sum(inner_imag, dim=2)
        inner_prod = inner_prod_real**2 + inner_prod_imag**2

        orig_norm = torch.sum(orig_real**2 + orig_imag**2, dim=2)
        esti_norm = torch.sum(esti_real**2 + esti_imag**2, dim=2)
        div_min = torch.clamp(orig_norm * esti_norm, min=1e-5)

        sgcs = inner_prod / div_min
        sgcs = torch.clamp(sgcs, max=1)
        if mode=='mean':
            valid_sgcs = torch.mean(sgcs)
        else:
            valid_sgcs = sgcs
        return valid_sgcs


class CNN_Encoder(torch.nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim

        self.conv1 = torch.nn.Conv2d(in_channels=2, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.bn1 = torch.nn.BatchNorm2d(32)

        self.conv2 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.bn2 = torch.nn.BatchNorm2d(32)

        self.res1_conv1 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res1_bn1 = torch.nn.BatchNorm2d(32)
        self.res1_conv2 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res1_bn2 = torch.nn.BatchNorm2d(32)

        self.res2_conv1 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res2_bn1 = torch.nn.BatchNorm2d(32)
        self.res2_conv2 = torch.nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1)
        self.res2_bn2 = torch.nn.BatchNorm2d(32)

        self.conv3 = torch.nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=2)
        self.bn3 = torch.nn.BatchNorm2d(64)

        self.res3_conv1 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res3_bn1 = torch.nn.BatchNorm2d(64)
        self.res3_conv2 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res3_bn2 = torch.nn.BatchNorm2d(64)

        self.res4_conv1 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res4_bn1 = torch.nn.BatchNorm2d(64)
        self.res4_conv2 = torch.nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1)
        self.res4_bn2 = torch.nn.BatchNorm2d(64)

        self.conv4 = torch.nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1, stride=2)
        self.bn4 = torch.nn.BatchNorm2d(128)

        self.res5_conv1 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res5_bn1 = torch.nn.BatchNorm2d(128)
        self.res5_conv2 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res5_bn2 = torch.nn.BatchNorm2d(128)

        self.res6_conv1 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res6_bn1 = torch.nn.BatchNorm2d(128)
        self.res6_conv2 = torch.nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1, stride=1)
        self.res6_bn2 = torch.nn.BatchNorm2d(128)

        self.dil_res_conv1 = torch.nn.Conv2d(in_channels=128, out_channels=192, kernel_size=3, padding=[1,2], stride=1, dilation=[1,2])
        self.dil_res_bn1 = torch.nn.BatchNorm2d(192)
        self.dil_res_conv2 = torch.nn.Conv2d(in_channels=192, out_channels=192, kernel_size=3, padding=[1,4], stride=1, dilation=[1,4])
        self.dil_res_bn2 = torch.nn.BatchNorm2d(192)
        self.dil_skip_conv = torch.nn.Conv2d(in_channels=128, out_channels=192, kernel_size=1)
        self.dil_skip_bn = torch.nn.BatchNorm2d(192)

        self.pool = torch.nn.AvgPool2d(kernel_size=[5,8])

        self.lin1 = torch.nn.Linear(192, 1024)
        self.lin2 = torch.nn.Linear(1024, self.latent_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = torch.nn.SiLU()(x)
        x = self.bn1(x)

        x = self.conv2(x)
        x = torch.nn.SiLU()(x)
        x_skip = self.bn2(x)

        x = self.res1_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res1_bn1(x)
        x = self.res1_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res1_bn2(x)
        x_skip = x + x_skip

        x = self.res2_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res2_bn1(x)
        x = self.res2_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res2_bn2(x)
        x_skip = x + x_skip

        x = self.conv3(x_skip)
        x = torch.nn.SiLU()(x)
        x_skip = self.bn3(x)

        x = self.res3_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res3_bn1(x)
        x = self.res3_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res3_bn2(x)
        x_skip = x + x_skip

        x = self.res4_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res4_bn1(x)
        x = self.res4_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res4_bn2(x)
        x_skip = x + x_skip

        x = self.conv4(x_skip)
        x = torch.nn.SiLU()(x)
        x_skip = self.bn4(x)

        x = self.res5_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res5_bn1(x)
        x = self.res5_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res5_bn2(x)
        x_skip = x + x_skip

        x = self.res6_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.res6_bn1(x)
        x = self.res6_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.res6_bn2(x)
        x_skip = x + x_skip

        x = self.dil_res_conv1(x_skip)
        x = torch.nn.SiLU()(x)
        x = self.dil_res_bn1(x)
        x = self.dil_res_conv2(x)
        x = torch.nn.SiLU()(x)
        x = self.dil_res_bn2(x)
        x_skip = self.dil_skip_conv(x_skip)
        x_skip = self.dil_skip_bn(x_skip)
        x_skip = x + x_skip

        x = self.pool(x_skip)
        x = torch.reshape(x, [-1, 192])
        x = self.lin1(x)
        x = torch.nn.SiLU()(x)
        x = self.lin2(x)
        x = torch.tanh(x)
        return x

class TF_Decoder(torch.nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_embed = 256
        self.seq_length = 19
        self.ffn_dim = 1024
        self.scale = 32 ** -0.5

        self.lin_embed = torch.nn.Linear(latent_dim, self.d_embed*self.seq_length, bias=False)

        pe = self.sin_cos_pe(d_embed=self.d_embed, seq_len=self.seq_length)
        self.pos_embed = torch.nn.Parameter(pe)

        self.ln1_1 = torch.nn.LayerNorm(self.d_embed)
        self.Q1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.K1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.V1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.O1 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.ln1_2 = torch.nn.LayerNorm(self.d_embed)
        self.ffn1_1 = torch.nn.Linear(self.d_embed, self.ffn_dim)
        self.ffn1_2 = torch.nn.Linear(self.ffn_dim, self.d_embed)

        self.ln2_1 = torch.nn.LayerNorm(self.d_embed)
        self.Q2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.K2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.V2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.O2 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.ln2_2 = torch.nn.LayerNorm(self.d_embed)
        self.ffn2_1 = torch.nn.Linear(self.d_embed, self.ffn_dim)
        self.ffn2_2 = torch.nn.Linear(self.ffn_dim, self.d_embed)

        self.ln3_1 = torch.nn.LayerNorm(self.d_embed)
        self.Q3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.K3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.V3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.O3 = torch.nn.Linear(self.d_embed, self.d_embed)
        self.ln3_2 = torch.nn.LayerNorm(self.d_embed)
        self.ffn3_1 = torch.nn.Linear(self.d_embed, self.ffn_dim)
        self.ffn3_2 = torch.nn.Linear(self.ffn_dim, self.d_embed)

        self.lin_out = torch.nn.Linear(self.d_embed*self.seq_length, 19*32*2, bias=False)

    def forward(self, x):

        x = self.lin_embed(x)
        x = torch.reshape(x, [-1, self.seq_length, self.d_embed])
        x_skip = x + self.pos_embed

        x = self.ln1_1(x_skip)
        x = self.MHA(x, self.Q1, self.K1, self.V1, self.O1, head_num=8, head_dim=32)
        x_skip = x + x_skip

        x = self.ln1_2(x_skip)
        x = self.ffn1_1(x)
        x = torch.nn.ReLU()(x)
        x = self.ffn1_2(x)
        x_skip = x + x_skip

        x = self.ln2_1(x_skip)
        x = self.MHA(x, self.Q2, self.K2, self.V2, self.O2, head_num=8, head_dim=32)
        x_skip = x + x_skip

        x = self.ln2_2(x_skip)
        x = self.ffn2_1(x)
        x = torch.nn.ReLU()(x)
        x = self.ffn2_2(x)
        x_skip = x + x_skip
        
        x = self.ln3_1(x_skip)
        x = self.MHA(x, self.Q3, self.K3, self.V3, self.O3, head_num=8, head_dim=32)
        x_skip = x + x_skip

        x = self.ln3_2(x_skip)
        x = self.ffn3_1(x)
        x = torch.nn.ReLU()(x)
        x = self.ffn3_2(x)
        x_skip = x + x_skip

        x = torch.reshape(x_skip, [-1, self.seq_length*self.d_embed])
        x = self.lin_out(x)

        x = torch.reshape(x, [-1, self.seq_length, 32, 2])
        x = torch.tanh(x)
        return x
    
    def MHA(self, x, Q, K, V, O, head_num, head_dim):
        q = Q(x)
        k = K(x)
        v = V(x)
        q = torch.reshape(q, [-1, self.seq_length, head_num, head_dim])
        k = torch.reshape(k, [-1, self.seq_length, head_num, head_dim])
        v = torch.reshape(v, [-1, self.seq_length, head_num, head_dim])
        q = torch.permute(q, [0, 2, 1, 3])
        k = torch.permute(k, [0, 2, 3, 1])
        v = torch.permute(v, [0, 2, 1, 3])
        attn_logits = torch.matmul(q, k) * self.scale
        with torch.cuda.amp.autocast(enabled=False):
            attn_score = torch.softmax(attn_logits, dim=-1, dtype=torch.float32).to(attn_logits.dtype)
        attn_out = torch.matmul(attn_score, v)
        attn_out = torch.permute(attn_out, [0, 2, 1, 3]) # B, head_num, seq_len, head_dim -> B, seq_len, head_num, head_dim
        attn_out = torch.reshape(attn_out, [-1, self.seq_length, head_num * head_dim])
        out = O(attn_out)
        return out

    def sin_cos_pe(self, d_embed: int, seq_len: int):
        position = torch.arange(seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_embed, 2, dtype=torch.float) * (-torch.log(torch.tensor(10000.0)) / d_embed))
        pe = torch.zeros(seq_len, d_embed)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe
    
class Autoencoder(torch.nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = CNN_Encoder(latent_dim=latent_dim)
        self.decoder = TF_Decoder(latent_dim=latent_dim)

    def forward(self, x):
        z = self.encoder(x)
        quant_z = self.quant_layer(z)
        x_hat = self.decoder(quant_z)
        return x_hat
    
    def quant_layer(self, z):
        x = torch.clamp(z, min=-1.0, max=1.0)
        x_q = (torch.round((x + 1) * 3 / 2)) / 3 * 2 - 1
        return x + (x_q - x).detach()
    

# train_lmdb_path = 'D:/cdl_lmdb/CDL_train'
# valid_lmdb_path = 'D:/cdl_lmdb/CDL_valid'

train_lmdb_path = '/mnt/d/cdl_lmdb/CDL_train'
valid_lmdb_path = '/mnt/d/cdl_lmdb/CDL_valid'

train_key_list = []
for slot_idx in range(80000):
    for ly in range(4):
        string = f'A|35|100|8,2|{slot_idx:06d}|{ly}'
        train_key_list.append(string)

valid_key_list = []
for slot_idx in range(10000):
    for ly in range(4):
        string = f'A|35|100|8,2|{slot_idx:06d}|{ly}'
        valid_key_list.append(string)

train_dataset = CSIDataset(lmdb_path=train_lmdb_path, key_list=train_key_list, input_shape='CNN')
valid_dataset = CSIDataset(lmdb_path=valid_lmdb_path, key_list=valid_key_list, input_shape='CNN')

train_batch_size = 512
valid_batch_size = 512
start_learning_rate = 0.0002
total_epoch = 4


model = Autoencoder(latent_dim=64).to('cuda')
no_decay_keywords = ["bias", "ln", "pe", "pos_embed"]

decay = []
no_decay = []
for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if any(k in name for k in no_decay_keywords):
        no_decay.append(param)
    else:
        decay.append(param)

optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 0.01},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=start_learning_rate,
            betas=[0.9, 0.999],
            eps=1.0e-8,
        )

model = torch.compile(model, backend="inductor", mode="max-autotune")

train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=train_batch_size, shuffle=True, num_workers=0, pin_memory=True, persistent_workers=False, drop_last=False)
valid_dataloader = torch.utils.data.DataLoader(dataset=valid_dataset, batch_size=valid_batch_size, shuffle=False, num_workers=0, pin_memory=True, persistent_workers=False, drop_last=False)

step_per_epoch = len(train_dataloader)

scheduler = WarmupCosine(optimizer=optimizer,warmup_steps=200, total_steps=total_epoch*step_per_epoch, min_lr=1.0e-6)

SGCS_loss = SGCS_score()
global_step = 0
for epoch in range(1, total_epoch + 1):
    model.train()
    scaler = torch.cuda.amp.GradScaler()
    for step_idx, (data, target) in enumerate(train_dataloader):
        optimizer.zero_grad()

        
        data, target = data.to('cuda'), target.to('cuda')
        # import time
        # start_time = time.time()
        with torch.cuda.amp.autocast():
            output = model(data)
            loss = 1-SGCS_loss(Y_pred=output, Y=target)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # end_time = time.time()
        # print(f'el time: {end_time - start_time} sec')

        scheduler.step()
        global_step += 1

        if (global_step % 100) == 0:
            print(f'EP: {epoch}, Step: {step_idx}, loss: {loss.item()}')

    model.eval()
    for step_idx, (data, target) in enumerate(valid_dataloader):
        data, target = data.to('cuda'), target.to('cuda')
        output = model(data)
        sgcs_score_temp = SGCS_loss(Y_pred=output, Y=target, mode='not')

        try:
            sgcs_score = np.concatenate([sgcs_score, sgcs_score_temp], axis=0)
        except:
            sgcs_score = sgcs_score_temp

    print(f'EP: {epoch}, Validation SGCS score: {np.mean(sgcs_score)}')
