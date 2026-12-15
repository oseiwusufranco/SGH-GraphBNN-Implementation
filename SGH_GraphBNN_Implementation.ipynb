"""SGH-GraphBNN: cached-embedding low-rank Hamiltonian Bayesian graph learning."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from types import SimpleNamespace
import os, sys, time, json, hashlib, zipfile, re, random, copy, platform, threading, traceback, warnings
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, log_loss)
from scipy.optimize import minimize_scalar
import psutil, arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib


CFG = {'seed': 42,
 'cohort': 150000,
 'chunk': 100000,
 'epochs': 100,
 'patience': 5,
 'batch': 4096,
 'hidden': 128,
 'rank': 16,
 'fanout': [10, 5],
 'k': 8,
 'lr': 0.002,
 'weight_decay': 1e-05,
 'smoothing': 0.01,
 'encoder_dropout': 0.1,
 'head_dropout': 0.25,
 'head_n': 20000,
 'chains': 2,
 'prior_variance': 1.0,
 'mc_passes': 10,
 'profile_n': 512,
 'profile_repeats': 3,
 'rf_trees': 100,
 'checkpoint_every': 100,
 'rhat_target': 1.01,
 'ess_target': 100,
 'knn_query_block': 512,
 'knn_ref_block': 8192,
 'seeds': [42, 123, 2024, 3407, 777],
 'cohort_policy': 'uniform priority sampling from source reserve with exclusion-reference IDs and '
                  'exact signatures removed',
 'head_policy': 'fixed class-proportional training subset',
 'profile_seed': 42,
 'reserve_modulus': 5}
SCFG = {'steps': [0.15, 0.08, 0.04, 0.02, 0.01],
 'batches': [2048, 4096, 8192, 12000, 16000],
 'friction': 1.2,
 'burn': 1000,
 'retain_every': 2,
 'pilot_steps': 160,
 'noise_diag_limit': 0.2,
 'noise_spectral_limit': 0.15,
 'max_q_rms': 12.0,
 'audit_every': 100,
 'checkpoint_every': 100,
 'init_scale': 1.25,
 'certainty_fraction': 0.08,
 'strata': 6,
 'quadratic_cv_max_dim': 32,
 'reference_burn': 600,
 'reference_limits': [2400, 4800, 9600],
 'reference_step': 0.16,
 'reference_mean_sd_tol': 0.15,
 'reference_sd_rel_tol': 0.2,
 'reference_mcse_multiplier': 4.0,
 'max_long_candidates': 3,
 'dense_limits': [3200, 6400, 12800, 25600, 38400],
 'low_limits': [3200, 6400, 12800, 25600]}
ORIGINAL=['GraphSAGE','Temperature_GraphSAGE','MC_Dropout_full','SGH_GraphBNN']
EXTRA=['Cached_deterministic','Cached_dense_SGHMC','Cached_MC_Dropout','RandomForest','MLP']
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(min(4,os.cpu_count() or 1))
if hasattr(torch.backends,'cudnn'):
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
if DEVICE.type=='cuda':
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def sync():
    if DEVICE.type=='cuda': torch.cuda.synchronize()

def atomic(path, writer):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+'.tmp')
    writer(tmp); os.replace(tmp,path)

def js(path, obj):
    atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),allow_nan=False)))

def csv(path, df): atomic(path, lambda p:df.to_csv(p,index=False))
def pt(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');torch.save(obj,tmp)
    if path.name.endswith('_progress.pt') and path.exists():os.replace(path,path.with_name(path.name+'.bak'))
    os.replace(tmp,path)
def checkpoint_exists(path):return path.exists() or path.with_name(path.name+'.bak').exists()
def loadpt(path): return torch.load(path,map_location='cpu',weights_only=False)
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()
def ids_hash(ids): return hashlib.sha256('\n'.join(map(str,ids)).encode()).hexdigest()
def rng_state(): return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all() if DEVICE.type=='cuda' else None)
def restore_rng(s):
    random.setstate(s[0]); np.random.set_state(s[1]); torch.set_rng_state(s[2]);
    if DEVICE.type=='cuda' and s[3] is not None: torch.cuda.set_rng_state_all(s[3])
def profile(fn):
    sync(); proc=psutil.Process(); base=proc.memory_info().rss; peak=[base]; stop=threading.Event()
    def poll():
        while not stop.wait(.005): peak[0]=max(peak[0],proc.memory_info().rss)
    t=threading.Thread(target=poll,daemon=True); t.start()
    if DEVICE.type=='cuda': torch.cuda.reset_peak_memory_stats(); gpu0=torch.cuda.memory_allocated()
    else: gpu0=0
    start=time.perf_counter()
    try: out=fn(); sync(); elapsed=time.perf_counter()-start
    finally: stop.set(); t.join(); peak[0]=max(peak[0],proc.memory_info().rss)
    return out,dict(seconds=elapsed,cpu_rss_peak_mb=peak[0]/2**20,cpu_rss_increment_mb=(peak[0]-base)/2**20,
                    gpu_peak_mb=torch.cuda.max_memory_allocated()/2**20 if DEVICE.type=='cuda' else 0.,gpu_resident_mb=gpu0/2**20,gpu_increment_mb=(torch.cuda.max_memory_allocated()-gpu0)/2**20 if DEVICE.type=='cuda' else 0.)
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef
import gc

def checked_load(path, expected):
    errors=[]
    for candidate in (path,path.with_name(path.name+'.bak')):
        if not candidate.exists():continue
        try:
            c=loadpt(candidate)
            if c.get('identity')!=expected:raise ValueError('checkpoint identity mismatch')
            if candidate!=path:
                print('Recovering previous valid checkpoint:',candidate,flush=True)
                atomic(path,lambda dest:shutil.copyfile(candidate,dest))
            return c
        except Exception as e:errors.append(str(e))
    raise RuntimeError(f'No valid checkpoint for {path}: {errors}')

def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def checked_json(path):
    return json.loads(Path(path).read_text())

import shutil, sklearn, scipy, matplotlib


SEEDS = [42, 123, 2024, 3407, 777]
PREFERRED = {('NF', 'primary', 'low_rank'): (2048, 0.15),
 ('NF', 'primary', 'dense'): (8192, 0.15),
 ('NF', 'holdout', 'low_rank'): (4096, 0.15),
 ('CIC', 'primary', 'low_rank'): (12000, 0.15),
 ('CIC', 'primary', 'dense'): (16000, 0.08),
 ('CIC', 'holdout', 'low_rank'): (4096, 0.15)}
CFG["sampler"] = SCFG
CFG["preferred_candidates"] = {"/".join(k): v for k, v in PREFERRED.items()}

SOURCE_MEMBERS = {'NF': [('02934b58528a226b_NFV3DATA-A11964_A11964/data/NF-ToN-IoT-v3.csv', 3736069055, 5302886266)],
 'CIC': [('MERGED_CSV/Merged01.csv', 3854870381, 147115614),
         ('MERGED_CSV/Merged02.csv', 562009292, 154639360),
         ('MERGED_CSV/Merged03.csv', 3159235416, 144064311),
         ('MERGED_CSV/Merged04.csv', 4158667121, 139782474),
         ('MERGED_CSV/Merged05.csv', 4141064039, 153858577),
         ('MERGED_CSV/Merged06.csv', 3685897797, 148376004),
         ('MERGED_CSV/Merged07.csv', 643516129, 145078394),
         ('MERGED_CSV/Merged08.csv', 806031264, 147113201),
         ('MERGED_CSV/Merged09.csv', 2387517011, 140238529),
         ('MERGED_CSV/Merged10.csv', 175175378, 189279680),
         ('MERGED_CSV/Merged11.csv', 1380374393, 187937973),
         ('MERGED_CSV/Merged12.csv', 897178307, 185310837),
         ('MERGED_CSV/Merged13.csv', 753140928, 146677937),
         ('MERGED_CSV/Merged14.csv', 805023745, 186540311),
         ('MERGED_CSV/Merged15.csv', 1765786173, 148412810),
         ('MERGED_CSV/Merged16.csv', 2758793026, 158106214),
         ('MERGED_CSV/Merged17.csv', 1303801982, 151106632),
         ('MERGED_CSV/Merged18.csv', 1490703205, 147513362),
         ('MERGED_CSV/Merged19.csv', 3428001332, 145027913),
         ('MERGED_CSV/Merged20.csv', 3135840386, 148686193),
         ('MERGED_CSV/Merged21.csv', 2285797164, 143085327),
         ('MERGED_CSV/Merged22.csv', 901778014, 152731221),
         ('MERGED_CSV/Merged23.csv', 3300856447, 142220251),
         ('MERGED_CSV/Merged24.csv', 4184840028, 153542038),
         ('MERGED_CSV/Merged25.csv', 3985613075, 144688091),
         ('MERGED_CSV/Merged26.csv', 2595932224, 181572383),
         ('MERGED_CSV/Merged27.csv', 665642960, 148887180),
         ('MERGED_CSV/Merged28.csv', 4025726974, 145934611),
         ('MERGED_CSV/Merged29.csv', 2565989135, 148223435),
         ('MERGED_CSV/Merged30.csv', 44424771, 143719665),
         ('MERGED_CSV/Merged31.csv', 223898854, 141004713),
         ('MERGED_CSV/Merged32.csv', 1037629824, 145464744),
         ('MERGED_CSV/Merged33.csv', 627595182, 163994297),
         ('MERGED_CSV/Merged34.csv', 2081746048, 185731135),
         ('MERGED_CSV/Merged35.csv', 2680784112, 190164566),
         ('MERGED_CSV/Merged36.csv', 2183861423, 153564144),
         ('MERGED_CSV/Merged37.csv', 3148736203, 142332741),
         ('MERGED_CSV/Merged38.csv', 4172794749, 150717367),
         ('MERGED_CSV/Merged39.csv', 2460243968, 139874681),
         ('MERGED_CSV/Merged40.csv', 2286621207, 143915067),
         ('MERGED_CSV/Merged41.csv', 319392913, 147277898),
         ('MERGED_CSV/Merged42.csv', 1689284103, 180077709),
         ('MERGED_CSV/Merged43.csv', 3795131538, 143017588),
         ('MERGED_CSV/Merged44.csv', 3189395341, 149972599),
         ('MERGED_CSV/Merged45.csv', 1162587182, 139154007),
         ('MERGED_CSV/Merged46.csv', 1270200291, 140142359),
         ('MERGED_CSV/Merged47.csv', 1292857420, 135841629),
         ('MERGED_CSV/Merged48.csv', 943836107, 135841629),
         ('MERGED_CSV/Merged49.csv', 3832783543, 132769679),
         ('MERGED_CSV/Merged50.csv', 2792279249, 124168219),
         ('MERGED_CSV/Merged51.csv', 58517223, 44297519),
         ('MERGED_CSV/Merged52.csv', 1667076936, 13578019),
         ('MERGED_CSV/Merged53.csv', 350678752, 187394155),
         ('MERGED_CSV/Merged54.csv', 2161319651, 150268183),
         ('MERGED_CSV/Merged55.csv', 2712520345, 155909259),
         ('MERGED_CSV/Merged56.csv', 2423213104, 153672571),
         ('MERGED_CSV/Merged57.csv', 706139760, 178722424),
         ('MERGED_CSV/Merged58.csv', 1821907504, 146595068),
         ('MERGED_CSV/Merged59.csv', 3049279085, 141968337),
         ('MERGED_CSV/Merged60.csv', 3585139843, 142876398),
         ('MERGED_CSV/Merged61.csv', 1307813411, 146983288),
         ('MERGED_CSV/Merged62.csv', 1808070048, 144903857),
         ('MERGED_CSV/Merged63.csv', 1559646164, 88473082)]}
SOURCE_SELECTION = {'NF': {'features': ['CLIENT_TCP_FLAGS',
                     'DNS_QUERY_TYPE',
                     'DNS_TTL_ANSWER',
                     'DST_TO_SRC_AVG_THROUGHPUT',
                     'DST_TO_SRC_IAT_AVG',
                     'DST_TO_SRC_IAT_MAX',
                     'DST_TO_SRC_IAT_MIN',
                     'DST_TO_SRC_IAT_STDDEV',
                     'DST_TO_SRC_SECOND_BYTES',
                     'DURATION_IN',
                     'DURATION_OUT',
                     'FLOW_DURATION_MILLISECONDS',
                     'FTP_COMMAND_RET_CODE',
                     'ICMP_IPV4_TYPE',
                     'ICMP_TYPE',
                     'IN_BYTES',
                     'IN_PKTS',
                     'L4_DST_PORT',
                     'L4_SRC_PORT',
                     'L7_PROTO',
                     'LONGEST_FLOW_PKT',
                     'MAX_IP_PKT_LEN',
                     'MAX_TTL',
                     'MIN_IP_PKT_LEN',
                     'MIN_TTL',
                     'NUM_PKTS_1024_TO_1514_BYTES',
                     'NUM_PKTS_128_TO_256_BYTES',
                     'NUM_PKTS_256_TO_512_BYTES',
                     'NUM_PKTS_512_TO_1024_BYTES',
                     'NUM_PKTS_UP_TO_128_BYTES',
                     'OUT_BYTES',
                     'OUT_PKTS',
                     'PROTOCOL',
                     'RETRANSMITTED_IN_BYTES',
                     'RETRANSMITTED_IN_PKTS',
                     'RETRANSMITTED_OUT_BYTES',
                     'RETRANSMITTED_OUT_PKTS',
                     'SERVER_TCP_FLAGS',
                     'SHORTEST_FLOW_PKT',
                     'SRC_TO_DST_AVG_THROUGHPUT',
                     'SRC_TO_DST_IAT_AVG',
                     'SRC_TO_DST_IAT_MAX',
                     'SRC_TO_DST_IAT_MIN',
                     'SRC_TO_DST_IAT_STDDEV',
                     'SRC_TO_DST_SECOND_BYTES',
                     'TCP_FLAGS',
                     'TCP_WIN_MAX_IN',
                     'TCP_WIN_MAX_OUT'],
        'reserved_members': [],
        'reference_a_ids_sha256': 'a19e4d412bc2d252158e6a4bfa89c1c3d12344ed152409c09ec3fa3dea6c3d3a',
        'reference_b_csv_sha256': '5ed41ed3bfe7997491279fba2cf053ac67879ebcb51cdea5b869a33ffb10ff71',
        'reference_b_ids_sha256': '12cab65b8f696d140eb280d5fdd02e737fb17afc288ecf90197c98c5e3a4e775',
        'cohort_csv_sha256': 'a08aebcf1c0702cfc61ac17005e6bdc1031d48068eaabc56a478578171dd8e01'},
 'CIC': {'features': ['ack_count',
                      'ack_flag_number',
                      'ARP',
                      'AVG',
                      'cwr_flag_number',
                      'DHCP',
                      'DNS',
                      'ece_flag_number',
                      'fin_count',
                      'fin_flag_number',
                      'Header_Length',
                      'HTTP',
                      'HTTPS',
                      'IAT',
                      'ICMP',
                      'IGMP',
                      'IPv',
                      'IRC',
                      'Max',
                      'Min',
                      'Number',
                      'Protocol Type',
                      'psh_flag_number',
                      'Rate',
                      'rst_count',
                      'rst_flag_number',
                      'SMTP',
                      'SSH',
                      'Std',
                      'syn_count',
                      'syn_flag_number',
                      'TCP',
                      'Telnet',
                      'Tot size',
                      'Tot sum',
                      'UDP',
                      'Variance'],
         'reserved_members': ['MERGED_CSV/Merged01.csv',
                              'MERGED_CSV/Merged02.csv',
                              'MERGED_CSV/Merged03.csv',
                              'MERGED_CSV/Merged04.csv',
                              'MERGED_CSV/Merged05.csv',
                              'MERGED_CSV/Merged07.csv',
                              'MERGED_CSV/Merged09.csv',
                              'MERGED_CSV/Merged10.csv',
                              'MERGED_CSV/Merged11.csv',
                              'MERGED_CSV/Merged12.csv',
                              'MERGED_CSV/Merged13.csv',
                              'MERGED_CSV/Merged14.csv',
                              'MERGED_CSV/Merged15.csv',
                              'MERGED_CSV/Merged16.csv',
                              'MERGED_CSV/Merged17.csv',
                              'MERGED_CSV/Merged20.csv',
                              'MERGED_CSV/Merged23.csv',
                              'MERGED_CSV/Merged24.csv',
                              'MERGED_CSV/Merged27.csv',
                              'MERGED_CSV/Merged31.csv',
                              'MERGED_CSV/Merged32.csv',
                              'MERGED_CSV/Merged34.csv',
                              'MERGED_CSV/Merged35.csv',
                              'MERGED_CSV/Merged36.csv',
                              'MERGED_CSV/Merged37.csv',
                              'MERGED_CSV/Merged39.csv',
                              'MERGED_CSV/Merged40.csv',
                              'MERGED_CSV/Merged42.csv',
                              'MERGED_CSV/Merged43.csv',
                              'MERGED_CSV/Merged44.csv',
                              'MERGED_CSV/Merged45.csv',
                              'MERGED_CSV/Merged46.csv',
                              'MERGED_CSV/Merged48.csv',
                              'MERGED_CSV/Merged49.csv',
                              'MERGED_CSV/Merged50.csv',
                              'MERGED_CSV/Merged51.csv',
                              'MERGED_CSV/Merged54.csv',
                              'MERGED_CSV/Merged55.csv',
                              'MERGED_CSV/Merged57.csv',
                              'MERGED_CSV/Merged58.csv',
                              'MERGED_CSV/Merged59.csv',
                              'MERGED_CSV/Merged60.csv',
                              'MERGED_CSV/Merged62.csv'],
         'reference_a_ids_sha256': 'd8665bbb7a1a1cd7032e30fda59f8340164e9a5c16c6c8901fd459978c15f6a8',
         'reference_b_csv_sha256': 'f484879886bbfa259e1949ed3bdb7ed15c0e2a8a1ad4f49d703605c8dced2adc',
         'reference_b_ids_sha256': '43661a671981d3c5f5999466f88dcb4001964866ffb175aa549981fd4dc90c4f',
         'cohort_csv_sha256': 'a2e4b3970584adf6fd530f4a473ad3d80f31067d4125cc3312d104fc27747d12'}}
SPLIT_ID_SHA256 = {('NF', 'primary'): {'train': '7951f94d1888d47e684cddfaa7af7213cf8f8dab10d682133b2fc7733ab61eb2',
                     'validation': 'd0bcb07f83454787e5d728b0e00446afc0f553e65c5709579f3ac0f06f0d6041',
                     'test': 'a236c67ee0bc3b71f09972eae872d04a19206dec7f0b462e30f716d1916c3a00'},
 ('NF', 'holdout'): {'train': 'c59cd617328362576a62dcdde499e261c548ee3e9da00945770fd5c544a05ff8',
                     'validation': '6d4a5caa32d77e4b9e3f647b214b581e8da5be81e14c68b12ecaebb2a9ac42a3',
                     'test': '380321236e494b7015581cbf31b6be03caed281d69b6deac22e990a1feffa63d'},
 ('CIC', 'primary'): {'train': 'dcf3da40db309fb0a707f1008e536a5a3b1bff8e6b2d59f191f017833eb95058',
                      'validation': '077dbb98a209a3db9451717b9f73ca528474fb997f98ce1c75e3c7158c2abdfe',
                      'test': '6742b0761531e2481852f996c9c11fc5bffe7c1aaa8eb0984952b918749eaddf'},
 ('CIC', 'holdout'): {'train': '374d1a6daba29a7911341e625f18060787f50897809bfb39e02c089a5b1f745e',
                      'validation': '1ac2b548b068457801a1ae1b63a5b376571c3bf6fcfb1f88d2bd630108996e64',
                      'test': '6d8d4ce1f03e3dbc96a69250addda64f5ad28f3c28b97e4fa10a5341a98e9b64'}}

class SourceArchive:
    """Read the study's CSV members, independent of ZIP compression or enclosing folders.

    Canonical member names are used for deterministic priorities and row identifiers.
    The uncompressed length and CRC identify the required source snapshot.
    """
    def __init__(self, path, ds):
        self.archive = zipfile.ZipFile(path)
        self.mapping = {}
        self.members = []
        try:
            for name, crc, size in SOURCE_MEMBERS[ds]:
                matches = [i for i in self.archive.infolist()
                           if not i.is_dir() and not i.filename.startswith('__MACOSX/')
                           and not Path(i.filename).name.startswith('._')
                           and i.CRC == crc and i.file_size == size
                           and Path(i.filename).name == Path(name).name]
                if len(matches) != 1:
                    raise ValueError(f'{ds}: expected exactly one matching {Path(name).name} '
                                     f'(CRC32 {crc:08x}, {size} bytes); found {len(matches)}')
                self.mapping[name] = matches[0]
                self.members.append(SimpleNamespace(filename=name, CRC=crc, file_size=size))
        except Exception:
            self.archive.close()
            raise

    def infolist(self):
        return list(self.members)

    def open(self, member):
        return self.archive.open(self.mapping[member.filename])

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.archive.close()


def archive_fingerprint(path, ds):
    with SourceArchive(path, ds) as archive:
        return [{'name': i.filename, 'crc32': i.CRC, 'bytes': i.file_size}
                for i in archive.infolist()]
def norm(s): return re.sub(r'[^a-z0-9]+','',str(s).lower())
NF_FAMILIES={'benign':'Benign','normal':'Benign','benigntraffic':'Benign','0':'Benign','backdoor':'Backdoor','ddos':'DDoS','dos':'DoS','injection':'Injection','mitm':'MITM','password':'Password','ransomware':'Ransomware','scanning':'Scanning','xss':'XSS','theft':'Theft'}
def family_of(value,ds):
    s=norm(value)
    if ds=='NF': return NF_FAMILIES.get(s)
    if s in ('benign','normal','benigntraffic'): return 'Benign'
    for prefix,f in [('ddos','DDoS'),('dos','DoS'),('mirai','Mirai'),('recon','Recon')]:
        if s.startswith(prefix): return f
    if s in ('dnsspoofing','mitmarpspoofing','spoofing'): return 'Spoofing'
    if s in ('dictionarybruteforce','bruteforce'): return 'BruteForce'
    if s in ('backdoormalware','browserhijacking','commandinjection','sqlinjection','uploadingattack','xss','webbased','web'): return 'Web'
    if s in ('vulnerabilityscan','hostdiscovery','osscan','pingsweep','portscan'): return 'Recon'
    return None

# Explicit source schemas. Unknown numeric columns are NOT silently admitted.
NF_ALLOWED=set('L4_SRC_PORT L4_DST_PORT PROTOCOL L7_PROTO IN_BYTES IN_PKTS OUT_BYTES OUT_PKTS TCP_FLAGS CLIENT_TCP_FLAGS SERVER_TCP_FLAGS FLOW_DURATION_MILLISECONDS DURATION_IN DURATION_OUT MIN_TTL MAX_TTL LONGEST_FLOW_PKT SHORTEST_FLOW_PKT MIN_IP_PKT_LEN MAX_IP_PKT_LEN SRC_TO_DST_SECOND_BYTES DST_TO_SRC_SECOND_BYTES RETRANSMITTED_IN_BYTES RETRANSMITTED_IN_PKTS RETRANSMITTED_OUT_BYTES RETRANSMITTED_OUT_PKTS SRC_TO_DST_AVG_THROUGHPUT DST_TO_SRC_AVG_THROUGHPUT NUM_PKTS_UP_TO_128_BYTES NUM_PKTS_128_TO_256_BYTES NUM_PKTS_256_TO_512_BYTES NUM_PKTS_512_TO_1024_BYTES NUM_PKTS_1024_TO_1514_BYTES TCP_WIN_MAX_IN TCP_WIN_MAX_OUT ICMP_TYPE ICMP_IPV4_TYPE DNS_QUERY_ID DNS_QUERY_TYPE DNS_TTL_ANSWER FTP_COMMAND_RET_CODE SRC_TO_DST_IAT_MIN SRC_TO_DST_IAT_MAX SRC_TO_DST_IAT_AVG SRC_TO_DST_IAT_STDDEV DST_TO_SRC_IAT_MIN DST_TO_SRC_IAT_MAX DST_TO_SRC_IAT_AVG DST_TO_SRC_IAT_STDDEV'.split())
CIC_ALLOWED=set('flow_duration Header_Length Protocol_Type Duration Rate Srate Drate fin_flag_number syn_flag_number rst_flag_number psh_flag_number ack_flag_number ece_flag_number cwr_flag_number ack_count syn_count fin_count urg_count rst_count HTTP HTTPS DNS Telnet SMTP SSH IRC TCP UDP DHCP ARP ICMP IPv IGMP Tot_sum Min Max AVG Std Tot_size IAT Number Magnitue Magnitude Radius Covariance Variance Weight'.split())

def schema(cols,ds):
    lookup={norm(c):c for c in cols}
    def find(*names): return next((lookup[norm(n)] for n in names if norm(n) in lookup),None)
    label=find('Label','class','target','binary_label'); attack=find('Attack','attack_type','attack_cat','attack_family','attack_class','Label_orig')
    if ds=='CIC' and attack is None: attack=label
    if ds=='NF' and attack is None: raise ValueError('NF archive must preserve Attack column (family labels).')
    src=find('IPV4_SRC_ADDR','src_ip','source_ip'); dst=find('IPV4_DST_ADDR','dst_ip','destination_ip')
    if ds=='NF' and not (src and dst and label): raise ValueError('NF requires endpoint and binary Label columns.')
    if not attack: raise ValueError('No original attack labels found')
    ts=find('FLOW_START_MILLISECONDS','FLOW_START_SECONDS','timestamp','flow_start','start_time') if ds=='NF' else None
    allow={norm(c) for c in (NF_ALLOWED if ds=='NF' else CIC_ALLOWED)}
    features=sorted([c for c in cols if norm(c) in allow],key=norm)
    # DNS transaction ID is identifier-like; not used in model.
    features=[c for c in features if norm(c)!='dnsqueryid']
    if len(features)<5: raise ValueError(f'Unexpected traffic feature schema: {list(cols)}')
    return dict(features=features,label=label,attack=attack,src=src,dst=dst,ts=ts,excluded=[c for c in cols if c not in features])

def row_bucket(start,end):
    a=np.arange(start,end,dtype=np.uint64)+np.uint64(0x9E3779B97F4A7C15)
    a=(a^(a>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    a=(a^(a>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    return (a^(a>>np.uint64(31)))%np.uint64(CFG['reserve_modulus'])


def reference_sample_a(path,ds,out):
    """Read every CSV in ZIP in chunks; retain bounded priority reservoirs per family."""
    out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(42); total=Counter(); raw=Counter(); unknown=Counter(); pools={}; files=[]; sch0=None; excluded_members=[]
    with SourceArchive(path,ds) as z:
        members=sorted([i for i in z.infolist() if i.filename.lower().endswith('.csv') and not i.filename.startswith('__MACOSX/') and not Path(i.filename).name.startswith('._')],key=lambda i:i.filename)
        if not members: raise ValueError(f'No supported CSV members in {path}.')
        # Preflight every CSV header before scanning any traffic rows.
        # Only the known UQ feature dictionary is excluded; unexpected files fail closed.
        traffic_members=[]
        for info in members:
            with z.open(info) as f: cols=pd.read_csv(f,nrows=0).columns.tolist()
            if ds=='NF' and norm(Path(info.filename).stem)=='netflowv3features':
                markers={norm(x) for x in ('IPV4_SRC_ADDR','IPV4_DST_ADDR','Label','Attack','src_ip','dst_ip','binary_label','attack_type')}
                if markers.intersection(map(norm,cols)):
                    raise ValueError(f'Ambiguous feature dictionary {info.filename}: {cols}')
                excluded_members.append(dict(member=info.filename,crc=info.CRC,reason='NetFlow feature dictionary (metadata)',columns=cols))
                print(ds,'metadata excluded:',info.filename,flush=True)
                continue
            try:
                sch=schema(cols,ds)
            except ValueError as e:
                raise ValueError(f'{ds}: invalid traffic CSV {info.filename}; columns={cols}; {e}') from e
            if sch0 is None: sch0=sch
            if sch['features']!=sch0['features']: raise ValueError(f'Inconsistent feature schema in {info.filename}')
            traffic_members.append((info,sch))
        if not traffic_members: raise ValueError(f'{ds}: no valid traffic CSV members in {path}')
        print(ds,'traffic CSV members:',[i.filename for i,_ in traffic_members],flush=True)
        for j,(info,sch) in enumerate(traffic_members):
            cols_used=list(dict.fromkeys(sch['features']+[sch[k] for k in ('label','attack','src','dst','ts') if sch[k]]))
            offset=0; file_counts=Counter()
            with z.open(info) as f:
                for chunk in pd.read_csv(f,usecols=cols_used,chunksize=CFG['chunk'],low_memory=False):
                    n=len(chunk); labels=chunk[sch['attack']].astype('string'); raw.update(labels.fillna('<MISSING>').value_counts().to_dict())
                    mapping={v:family_of(v,ds) for v in labels.dropna().unique()}; fam=labels.map(mapping)
                    valid=fam.notna(); unknown.update(labels[~valid].fillna('<MISSING>').value_counts().to_dict())
                    y=(fam!='Benign').astype(int)
                    if ds=='NF':
                        binary=pd.to_numeric(chunk[sch['label']],errors='coerce'); valid &= binary.isin([0,1]) & (binary==y)
                        valid &= chunk[sch['src']].notna() & chunk[sch['dst']].notna()
                    total.update(fam[valid].value_counts().to_dict()); file_counts.update(fam[valid].value_counts().to_dict())
                    keys=rng.random(n)
                    for family in fam[valid].unique():
                        idx=np.flatnonzero((valid & (fam==family)).to_numpy(dtype=bool,na_value=False)); cap=6000; prev=pools.get(family)
                        if prev is not None and len(prev)>=cap: idx=idx[keys[idx]<prev['_priority'].max()]
                        if not len(idx): continue
                        if len(idx)>cap: idx=idx[np.argpartition(keys[idx],cap-1)[:cap]]
                        d=chunk.iloc[idx][sch['features']].apply(pd.to_numeric,errors='coerce').copy()
                        d['_id']=[f'{info.filename}:{offset+i}' for i in idx]; d['_file']=info.filename
                        d['_raw_label']=labels.iloc[idx].to_numpy(); d['_family']=family; d['_y']=(family!='Benign')*1; d['_priority']=keys[idx]
                        if ds=='NF':
                            d['_src']=chunk[sch['src']].iloc[idx].astype(str).to_numpy(); d['_dst']=chunk[sch['dst']].iloc[idx].astype(str).to_numpy()
                            if sch['ts']: d['_time']=chunk[sch['ts']].iloc[idx].to_numpy()
                        pools[family]=pd.concat([prev,d],ignore_index=True).nsmallest(cap,'_priority') if prev is not None else d
                    offset+=n
            files.append(dict(member=info.filename,crc=info.CRC,uncompressed=info.file_size,rows=offset,usable=sum(file_counts.values()),families=dict(file_counts)))
            if j%10==0 or j==len(traffic_members)-1: print(ds,'inventory',j+1,'/',len(traffic_members),'rows',sum(f['rows'] for f in files),flush=True)
    report=dict(dataset=ds,archive=str(path),files=files,excluded_members=excluded_members,raw_labels=dict(raw),unknown_labels=dict(unknown),usable_families=dict(total),raw_rows=sum(f['rows'] for f in files),usable_rows=sum(total.values()),schema=sch0,excluded_rows=sum(f['rows'] for f in files)-sum(total.values()))
    js(out/'inventory.json',report)
    if 'Benign' not in pools or len(pools)<2: raise ValueError(f'{ds}: both classes required; inspect inventory')
    # Uniform priority sample with minimum family coverage.
    allpool=pd.concat(pools.values(),ignore_index=True); primary=allpool.nsmallest(6000,'_priority').copy()
    additions=[]
    for fam,pool in pools.items():
        missing=max(0,min(160,len(pool))-int((primary._family==fam).sum()))
        if missing: additions.append(pool[~pool._id.isin(primary._id)].nsmallest(missing,'_priority'))
    cohort=pd.concat([primary]+additions,ignore_index=True).sort_values('_id').reset_index(drop=True)
    assert cohort._id.is_unique
    csv(out/'cohort.csv',cohort); report['cohort_families']=cohort._family.value_counts().to_dict(); report['reference_additions']=len(cohort)-len(primary); js(out/'inventory.json',report)
    return cohort,sch0['features'],report

def reference_sample_b(path,ds,out):
    """Uniform priority sample from a designated exclusion-reference partition.
    Checkpoint after each source member and every 20 chunks. Resume may reread compressed prefix.
    """
    out.mkdir(parents=True,exist_ok=True)
    ck=out/'inventory_progress.joblib'; pool=None; offset_done=0; done=[]; counts=Counter(); unknown=Counter(); raw=0
    current=None
    with SourceArchive(path,ds) as z:
        traffic=[]; excluded=[]; sch0=None
        for info in sorted(z.infolist(),key=lambda i:i.filename):
            if not info.filename.lower().endswith('.csv') or info.filename.startswith('__MACOSX/') or Path(info.filename).name.startswith('._'):continue
            if ds=='NF' and norm(Path(info.filename).stem)=='netflowv3features':
                excluded.append(info.filename);continue
            with z.open(info) as f: cols=pd.read_csv(f,nrows=0).columns.tolist()
            sch=schema(cols,ds)
            if sch0 is None:sch0=sch
            assert sch['features']==sch0['features'],info.filename
            traffic.append((info,sch))
        assert traffic,ds
        # CIC source-file allocation for the exclusion reference.
        if ds=='CIC':
            order=np.random.default_rng(42).permutation(len(traffic))
            assert len(traffic)>=6,'CIC requires distinct source files for grouped splits'
            take=min(20,max(3,len(traffic)//3))
            chosen=set(order[:take]); selected=[v for i,v in enumerate(traffic) if i in chosen]
        else:selected=traffic
        identity=digest(dict(run=RUN_HASH,dataset=ds,selected=[i.filename for i,_ in selected]))
        if ck.exists():
            c=joblib.load(ck);assert c['identity']==identity
            pool,offset_done,done,counts,unknown,raw,current=(c[k] for k in ('pool','offset','done','counts','unknown','raw','current'))
            print(ds,'inventory progress restored',len(done),'members',offset_done,'rows in current member',flush=True)
        def persist():
            atomic(ck,lambda p:joblib.dump(dict(identity=identity,pool=pool,offset=offset_done,done=done,counts=counts,unknown=unknown,raw=raw,current=current),p,compress=1))
        for j,(info,sch) in enumerate(selected):
            if info.filename in done:continue
            if current!=info.filename:current=info.filename;offset_done=0
            cols_used=list(dict.fromkeys(sch['features']+[sch[k] for k in ('label','attack','src','dst','ts') if sch[k]]))
            offset=0
            with z.open(info) as f:
                for chunk in pd.read_csv(f,usecols=cols_used,chunksize=CFG['chunk'],low_memory=False):
                    n=len(chunk);start=offset;offset+=n
                    if offset<=offset_done:continue
                    assert start==offset_done,'Inventory chunk boundaries changed'
                    # NF exclusion-reference source bucket.
                    eligible=np.ones(n,bool) if ds=='CIC' else (row_bucket(start,offset)==0)
                    labels=chunk[sch['attack']].astype('string');mapping={v:family_of(v,ds) for v in labels.dropna().unique()};fam=labels.map(mapping)
                    valid=fam.notna().to_numpy() & eligible;y=(fam!='Benign').astype(int)
                    if ds=='NF':
                        binary=pd.to_numeric(chunk[sch['label']],errors='coerce');valid &= (binary.isin([0,1]) & (binary==y) & chunk[sch['src']].notna() & chunk[sch['dst']].notna()).to_numpy()
                    raw+=int(eligible.sum());unknown.update(labels[eligible & ~valid].fillna('<MISSING>').value_counts().to_dict());counts.update(fam[valid].value_counts().to_dict())
                    # Chunk-independent deterministic RNG. Resume does not change priorities.
                    key=int(hashlib.sha256(f'{info.filename}:{start}:42'.encode()).hexdigest()[:16],16)
                    keys=np.random.default_rng(key).random(n);idx=np.flatnonzero(valid)
                    if pool is not None and len(pool)>=100000:idx=idx[keys[idx]<pool._priority.max()]
                    if len(idx)>100000:idx=idx[np.argpartition(keys[idx],100000-1)[:100000]]
                    if len(idx):
                        d=chunk.iloc[idx][sch['features']].apply(pd.to_numeric,errors='coerce').copy()
                        d['_id']=[f'{info.filename}:{start+i}' for i in idx];d['_file']=info.filename;d['_raw_label']=labels.iloc[idx].to_numpy();d['_family']=fam.iloc[idx].to_numpy();d['_y']=y.iloc[idx].to_numpy();d['_priority']=keys[idx]
                        if ds=='NF':
                            d['_src']=chunk[sch['src']].iloc[idx].astype(str).to_numpy();d['_dst']=chunk[sch['dst']].iloc[idx].astype(str).to_numpy()
                            if sch['ts']:d['_time']=chunk[sch['ts']].iloc[idx].to_numpy()
                        pool=(pd.concat([pool,d],ignore_index=True) if pool is not None else d).nsmallest(100000,'_priority')
                    offset_done=offset
                    if (start//CFG['chunk']+1)%20==0:
                        persist();print(ds,'member',j+1,'/',len(selected),'rows',offset,flush=True)
            done.append(info.filename);current=None;offset_done=0;persist();print(ds,'completed member',j+1,'/',len(selected),flush=True)
        assert pool is not None and pool._id.is_unique and pool._y.nunique()==2
        cohort=pool.sort_values('_id').reset_index(drop=True)
        report=dict(dataset=ds,archive=str(path),schema=sch0,reference_source_rows=raw,reference_usable_rows=sum(counts.values()),usable_families=dict(counts),excluded_labels=dict(unknown),excluded_members=excluded,reference_members=[i.filename for i,_ in selected],reserved_members=[i.filename for i,_ in traffic if i.filename not in {x.filename for x,_ in selected}],nf_reference_rule='splitmix64(row index) modulo 5 == 0' if ds=='NF' else None,cohort_families=cohort._family.value_counts().to_dict(),cohort_rows=len(cohort),sampling='uniform priority sample; no family topups')
        csv(out/'cohort.csv',cohort);js(out/'inventory.json',report)
        return cohort,sch0['features'],report


_EXCLUSION_CACHE = {}


def prior_exclusions(ds):
    """Reconstruct the data-only exclusion references and their exact feature groups."""
    if ds in _EXCLUSION_CACHE:
        return _EXCLUSION_CACHE[ds]
    meta = SOURCE_SELECTION[ds]
    cols = meta['features']
    ids, groups, records = set(), [], []
    for label, builder in [('a', reference_sample_a), ('b', reference_sample_b)]:
        directory = RESULTS_ROOT / 'exclusion_reference' / RUN_HASH[:16] / ds / label
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'cohort.csv'
        marker = directory / 'verified.json'
        if not marker.exists():
            builder(ARCHIVES[ds], ds, directory)
        frame = pd.read_csv(path, dtype={'_id': str}, float_precision='round_trip')
        if not frame._id.is_unique:
            raise ValueError(f'{ds}: nonunique exclusion-reference row identifiers')
        id_sha = ids_hash(frame._id)
        if id_sha != meta[f'reference_{label}_ids_sha256']:
            raise ValueError(f'{ds}: exclusion reference {label} does not match the study identifiers')
        csv_sha = file_sha(path)
        if label == 'b' and csv_sha != meta['reference_b_csv_sha256']:
            raise ValueError(f'{ds}: exclusion reference b differs from the study data; verify the source and dependency versions')
        if marker.exists() and checked_json(marker)['sha256'] != csv_sha:
            raise ValueError(f'{ds}: cached exclusion reference {label} has changed')
        js(marker, {'sha256': csv_sha, 'ids_sha256': id_sha})
        ids.update(frame._id)
        groups.append(signatures(frame, cols))
        records.append(dict(reference=label, rows=len(frame), sha256=csv_sha, id_sha256=id_sha))
    result = (ids, np.unique(np.concatenate(groups)), records)
    _EXCLUSION_CACHE[ds] = result
    return result

def inventory(path,ds,out):
    """Uniform priority sampling from the fixed evaluation source reserve."""
    out.mkdir(parents=True,exist_ok=True)
    ck=out/'inventory_progress.joblib'; pool=None; offset_done=0; done=[]; counts=Counter(); unknown=Counter(); raw=0
    current=None; checked=0; rejected=0
    prior_ids,prior_groups,prior_records=prior_exclusions(ds)
    with SourceArchive(path,ds) as z:
        traffic=[]; excluded=[]; sch0=None
        for info in sorted(z.infolist(),key=lambda i:i.filename):
            if not info.filename.lower().endswith('.csv') or info.filename.startswith('__MACOSX/') or Path(info.filename).name.startswith('._'):continue
            if ds=='NF' and norm(Path(info.filename).stem)=='netflowv3features':
                excluded.append(info.filename);continue
            with z.open(info) as f: cols=pd.read_csv(f,nrows=0).columns.tolist()
            sch=schema(cols,ds)
            if sch0 is None:sch0=sch
            assert sch['features']==sch0['features'],info.filename
            traffic.append((info,sch))
        assert traffic,ds
        # CIC uses the reserved source members; NF excludes bucket 0.
        assert sch0['features']==SOURCE_SELECTION[ds]['features'], 'Feature schema changed'
        if ds=='CIC':
            reserved=set(SOURCE_SELECTION[ds]['reserved_members']); selected=[v for v in traffic if v[0].filename in reserved]
            assert len(selected)>=3 and {v[0].filename for v in selected}==reserved
        else:selected=traffic
        identity=digest(dict(run=RUN_HASH,dataset=ds,selected=[i.filename for i,_ in selected]))
        if ck.exists():
            c=joblib.load(ck);assert c['identity']==identity
            pool,offset_done,done,counts,unknown,raw,current=(c[k] for k in ('pool','offset','done','counts','unknown','raw','current'))
            checked=c['checked'];rejected=c['rejected']
            print(ds,'inventory progress restored',len(done),'members',offset_done,'rows in current member',flush=True)
        def persist():
            atomic(ck,lambda p:joblib.dump(dict(identity=identity,pool=pool,offset=offset_done,done=done,counts=counts,unknown=unknown,raw=raw,current=current,checked=checked,rejected=rejected),p,compress=1))
        for j,(info,sch) in enumerate(selected):
            if info.filename in done:continue
            if current!=info.filename:current=info.filename;offset_done=0
            cols_used=list(dict.fromkeys(sch['features']+[sch[k] for k in ('label','attack','src','dst','ts') if sch[k]]))
            offset=0
            with z.open(info) as f:
                for chunk in pd.read_csv(f,usecols=cols_used,chunksize=CFG['chunk'],low_memory=False):
                    n=len(chunk);start=offset;offset+=n
                    if offset<=offset_done:continue
                    assert start==offset_done,'Inventory chunk boundaries changed'
                    # NF evaluation reserve: four of five predeclared source-row buckets.
                    eligible=np.ones(n,bool) if ds=='CIC' else (row_bucket(start,offset)!=0)
                    labels=chunk[sch['attack']].astype('string');mapping={v:family_of(v,ds) for v in labels.dropna().unique()};fam=labels.map(mapping)
                    valid=fam.notna().to_numpy() & eligible;y=(fam!='Benign').astype(int)
                    if ds=='NF':
                        binary=pd.to_numeric(chunk[sch['label']],errors='coerce');valid &= (binary.isin([0,1]) & (binary==y) & chunk[sch['src']].notna() & chunk[sch['dst']].notna()).to_numpy()
                    raw+=int(eligible.sum());unknown.update(labels[eligible & ~valid].fillna('<MISSING>').value_counts().to_dict());counts.update(fam[valid].value_counts().to_dict())
                    # Chunk-independent deterministic RNG. Resume does not change priorities.
                    key=int(hashlib.sha256(f'{info.filename}:{start}:42'.encode()).hexdigest()[:16],16)
                    keys=np.random.default_rng(key).random(n);idx=np.flatnonzero(valid)
                    if pool is not None and len(pool)>=CFG['cohort']:idx=idx[keys[idx]<pool._priority.max()]
                    # Only rows capable of entering the priority reservoir need expensive prior-signature checks.
                    # Exclude before truncation, so the result is the uniform priority sample of eligible rows.
                    if len(idx):
                        candidates=chunk.iloc[idx][sch['features']].apply(pd.to_numeric,errors='coerce')
                        old_group=np.isin(signatures(candidates,sch['features']),prior_groups)
                        old_id=np.array([f'{info.filename}:{start+i}' in prior_ids for i in idx],dtype=bool)
                        checked+=len(idx);rejected+=int((old_group|old_id).sum());idx=idx[~(old_group|old_id)]
                    if len(idx)>CFG['cohort']:idx=idx[np.argpartition(keys[idx],CFG['cohort']-1)[:CFG['cohort']]]
                    if len(idx):
                        d=chunk.iloc[idx][sch['features']].apply(pd.to_numeric,errors='coerce').copy()
                        d['_id']=[f'{info.filename}:{start+i}' for i in idx];d['_file']=info.filename;d['_raw_label']=labels.iloc[idx].to_numpy();d['_family']=fam.iloc[idx].to_numpy();d['_y']=y.iloc[idx].to_numpy();d['_priority']=keys[idx]
                        if ds=='NF':
                            d['_src']=chunk[sch['src']].iloc[idx].astype(str).to_numpy();d['_dst']=chunk[sch['dst']].iloc[idx].astype(str).to_numpy()
                            if sch['ts']:d['_time']=chunk[sch['ts']].iloc[idx].to_numpy()
                        pool=(pd.concat([pool,d],ignore_index=True) if pool is not None else d).nsmallest(CFG['cohort'],'_priority')
                    offset_done=offset
                    if (start//CFG['chunk']+1)%20==0:
                        persist();print(ds,'member',j+1,'/',len(selected),'rows',offset,flush=True)
            done.append(info.filename);current=None;offset_done=0;persist();print(ds,'completed member',j+1,'/',len(selected),flush=True)
        assert pool is not None and pool._id.is_unique and pool._y.nunique()==2
        cohort=pool.sort_values('_id').reset_index(drop=True)
        assert len(cohort)==CFG['cohort'], 'Insufficient eligible rows for evaluation cohort'
        assert not set(cohort._id)&prior_ids and not np.isin(signatures(cohort,sch0['features']),prior_groups).any()
        report=dict(dataset=ds,archive=str(path),schema=sch0,reserve_source_rows=raw,reserve_label_usable_rows=sum(counts.values()),usable_families_before_prior_exclusion=dict(counts),excluded_labels=dict(unknown),excluded_members=excluded,evaluation_members=[i.filename for i,_ in selected],nf_reserve_rule='splitmix64(row index) modulo 5 != 0' if ds=='NF' else None,cohort_families=cohort._family.value_counts().to_dict(),cohort_rows=len(cohort),sampling='uniform priority sample; no family topups; exclusion-reference exact feature groups and IDs excluded before inclusion',prior_sources=prior_records,priority_candidates_checked=checked,priority_candidates_rejected=rejected,prior_id_overlap=0,prior_exact_signature_overlap=0)
        csv(out/'cohort.csv',cohort)
        if file_sha(out/'cohort.csv') != SOURCE_SELECTION[ds]['cohort_csv_sha256']:
            raise ValueError(f'{ds}: reconstructed study cohort checksum mismatch; verify data and environment')
        js(out/'inventory.json',report)
        return cohort,sch0['features'],report

# Duplicate keys exclude labels, identifiers and timestamps; normalize nonfinite/missing to the fixed imputation rule.
def numeric(df,cols): return np.nan_to_num(df[cols].to_numpy(dtype=np.float64),nan=0.,posinf=0.,neginf=0.)
def signatures(df,cols):
    x=numeric(df,cols);x[x==0]=0.0
    return pd.util.hash_pandas_object(pd.DataFrame(x),index=False).to_numpy()
def both(df,ix): return len(ix)>0 and df.iloc[ix]._y.nunique()==2

def partition(df,features,ds,protocol):
    groups=signatures(df,features); y=df._y.to_numpy(); rng=np.random.default_rng(42); allidx=np.arange(len(df)); discarded=np.array([],dtype=int); held=None
    def random_groups(idx):
        # 5/40 folds approximate 12%; 3/40 approximate 8%. Greedy randomized group assignment with class support.
        ug=np.unique(groups[idx]);
        for _ in range(128):
            perm=rng.permutation(ug); a=int(.8*len(ug)); b=int(.88*len(ug)); sets=[idx[np.isin(groups[idx],g)] for g in (perm[:a],perm[a:b],perm[b:])]
            if all(both(df,s) for s in sets): return sets
        raise ValueError('Cannot obtain group-disjoint splits with both classes')
    if ds=='CIC':
        if protocol=='holdout':
            counts=df[df._y==1]._family.value_counts();held='DDoS'
            assert counts.get(held,0)>=30,'DDoS holdout support missing'
        files=np.unique(df._file); assert len(files)>=3
        # File membership selected by size and class support only, never model results.
        best=None; labels=df._family.to_numpy(); f=df._file.to_numpy()
        for _ in range(128):
            perm=rng.permutation(files); nv=max(1,round(.08*len(files))); nt=max(1,round(.12*len(files)))
            tr0=allidx[np.isin(f,perm[nv+nt:])];va0=allidx[np.isin(f,perm[:nv])];te0=allidx[np.isin(f,perm[nv:nv+nt])]
            if held:
                tr0=tr0[labels[tr0]!=held];va0=va0[labels[va0]!=held]
            if not all(both(df,s) for s in (tr0,va0,te0)):continue
            if held and (not np.any(labels[te0]==held) or not np.any((labels[te0]!=held)&(y[te0]==1))):continue
            sizes=np.array([len(tr0),len(va0),len(te0)]); rate=np.array([y[s].mean() for s in (tr0,va0,te0)])
            score=np.abs(sizes/sizes.sum()-[.8,.08,.12]).sum()+abs(rate[0]-rate[1])+(abs(rate[0]-rate[2]) if not held else 0)
            if best is None or score<best[0]:best=(score,tr0,va0,te0)
        if best is None:raise ValueError('No valid file-group partition')
        _,tr,va,te=best
        va=va[~np.isin(groups[va],groups[tr])];te=te[~np.isin(groups[te],groups[np.r_[tr,va]])]
        if held:assert held not in set(labels[np.r_[tr,va]])
        assert not set(f[tr])&set(f[va]) and not set(f[tr])&set(f[te]) and not set(f[va])&set(f[te])
        discarded=np.setdiff1d(allidx,np.r_[tr,va,te])
    elif protocol=='primary':tr,va,te=random_groups(allidx)
    else:
        # Prefer genuine start timestamps; otherwise endpoint-disjoint alternative. No duration-as-time proxy.
        times=None
        if '_time' in df:
            t=pd.to_numeric(df._time,errors='coerce')
            if t.notna().all() and t.nunique()>10: times=t.to_numpy()
            else:
                dt=pd.to_datetime(df._time,errors='coerce',utc=True)
                if dt.notna().all() and dt.nunique()>10: times=dt.astype('int64').to_numpy()
        if times is not None:
            order=np.argsort(times,kind='stable'); a,b=times[order[int(.8*len(df))]],times[order[int(.88*len(df))]]
            tr=allidx[times<a]; va=allidx[(times>=a)&(times<b)]; te=allidx[times>=b]
            va=va[~np.isin(groups[va],groups[tr])]; te=te[~np.isin(groups[te],groups[np.r_[tr,va]])]
            if all(both(df,s) for s in (tr,va,te)): held={'type':'temporal','cutoffs':[str(a),str(b)]}
        if held is None:
            raise ValueError('NF temporal protocol lacks both classes.')
        discarded=np.setdiff1d(allidx,np.r_[tr,va,te])
    sets={k:np.sort(v) for k,v in zip(('train','validation','test'),(tr,va,te))}
    for k,v in sets.items(): assert both(df,v),k
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not np.intersect1d(sets[a],sets[b]).size and not np.intersect1d(groups[sets[a]],groups[sets[b]]).size
    return sets,held,discarded,groups

class Transform:
    def fit(self,df,cols,idx,ds):
        x=numeric(df.iloc[idx],cols); var=x.var(axis=0); self.cols=[cols[j] for j in sorted(range(len(cols)),key=lambda j:(-var[j],cols[j]))[:32]] if ds=='NF' else list(cols)
        self.ds=ds; self.scaler=StandardScaler().fit(numeric(df.iloc[idx],self.cols)); return self
    def apply(self,df):
        x=self.scaler.transform(numeric(df,self.cols)).astype('float32');
        if self.ds=='NF': x=np.c_[x,np.linalg.norm(x,axis=1)]
        assert np.isfinite(x).all(); return x

# Native PyTorch mean GraphSAGE with fixed seeded neighbour sampling, no full-graph propagation per minibatch.
# Two-hop fanout outer 10, inner 5 (recorded); padding is masked, not a self-loop.
def neighbor_table(n,edges,fanout,rng):
    lists=[[] for _ in range(n)]
    for s,d in edges: lists[int(d)].append(int(s))
    tables=[]
    for k in fanout:
        layer_rng=np.random.default_rng(int(rng.integers(0,2**32-1)))
        a=np.full((n,k),-1,dtype=np.int64)
        for i,l in enumerate(lists):
            if l:
                l=np.unique(l); l=layer_rng.choice(l,min(k,len(l)),replace=False); a[i,:len(l)]=l
        tables.append(a)
    return tables

class Graph:
    def __init__(self,x,edges,units,seed):
        self.x=torch.tensor(x,device=DEVICE,dtype=torch.float32); self.units=torch.tensor(units,device=DEVICE,dtype=torch.long)
        self.edges=np.asarray(edges,dtype=np.int64).reshape(-1,2); assert not len(self.edges) or (self.edges.min()>=0 and self.edges.max()<len(x))
        self.tables=[torch.tensor(a,device=DEVICE) for a in neighbor_table(len(x),self.edges,CFG['fanout'],np.random.default_rng(seed))]

class BlockKNN:
    def __init__(self,x):
        self.ref=torch.as_tensor(x,dtype=torch.float64,device=DEVICE)
    @torch.no_grad()
    def kneighbors(self,x,n_neighbors=1,return_distance=True,exclude_self=False):
        q=torch.as_tensor(x,dtype=torch.float64,device=DEVICE);k=min(n_neighbors,len(self.ref)-int(exclude_self));assert k>0
        all_d=[];all_i=[]
        for a in range(0,len(q),CFG['knn_query_block']):
            v=q[a:a+CFG['knn_query_block']];bd=torch.full((len(v),k),float('inf'),device=DEVICE,dtype=torch.float64);bi=torch.full((len(v),k),-1,device=DEVICE,dtype=torch.long)
            for b in range(0,len(self.ref),CFG['knn_ref_block']):
                r=self.ref[b:b+CFG['knn_ref_block']];d=torch.cdist(v,r,p=2,compute_mode='donot_use_mm_for_euclid_dist')
                if exclude_self:
                    ii=torch.arange(a,a+len(v),device=DEVICE)-b;ok=(ii>=0)&(ii<len(r));d[torch.arange(len(v),device=DEVICE)[ok],ii[ok]]=float('inf')
                dd,ind=d.topk(min(k,len(r)),largest=False,dim=1);dd=torch.cat([bd,dd],1);ind=torch.cat([bi,ind+b],1);bd,which=dd.topk(k,largest=False,dim=1);bi=ind.gather(1,which)
            # Recompute returned distances without cancellation from the matrix-product identity.
            exact=(v[:,None,:]-self.ref[bi]).square().sum(-1).sqrt();exact,order=exact.sort(1);bi=bi.gather(1,order)
            all_d.append(exact.cpu().numpy());all_i.append(bi.cpu().numpy())
        ids=np.concatenate(all_i);return (np.concatenate(all_d),ids) if return_distance else ids

class GraphBuilder:
    def __init__(self,ds,df,x,seed,precomputed_neighbors=None):
        self.ds=ds; self.seed=seed; self.x=x
        if ds=='NF':
            self.nodes=sorted(set(df._src)|set(df._dst)); self.lookup={s:i for i,s in enumerate(self.nodes)}
            units=np.array([[self.lookup[s],self.lookup[d]] for s,d in zip(df._src,df._dst)]); n=len(self.nodes)
            sums=np.zeros((n,x.shape[1]),dtype=np.float64); cnt=np.zeros(n)
            for u in (units[:,0],units[:,1]): np.add.at(sums,u,x); np.add.at(cnt,u,1)
            self.node_x=(sums/np.maximum(cnt[:,None],1)).astype('float32'); self.edges=units
            self.train=Graph(self.node_x,self.edges,units,seed)
        else:
            self.knn=BlockKNN(x)
            nb=precomputed_neighbors if precomputed_neighbors is not None else self.knn.kneighbors(x,n_neighbors=CFG['k'],return_distance=False,exclude_self=True); edges=np.c_[nb.reshape(-1),np.repeat(np.arange(len(x)),nb.shape[1])]
            self.edges=np.array(edges); self.train=Graph(x,self.edges,np.arange(len(x))[:,None],seed)
            self.train.tables=[]
            for f in CFG['fanout']:
                t=np.full((len(x),f),-1,dtype=np.int64);t[:,:min(f,nb.shape[1])]=nb[:,:min(f,nb.shape[1])];self.train.tables.append(torch.as_tensor(t,device=DEVICE))
    def query(self,df,x,precomputed_neighbors=None):
        if self.ds=='NF':
            # Known nodes retain training-only representations; unknown endpoints have zero feature / no neighbours.
            lookup=dict(self.lookup); new=sorted((set(df._src)|set(df._dst))-set(lookup)); lookup.update({s:len(self.nodes)+i for i,s in enumerate(new)})
            units=np.array([[lookup[s],lookup[d]] for s,d in zip(df._src,df._dst)]); xx=np.concatenate([self.node_x,np.zeros((len(new),x.shape[1]),np.float32)])
            return self.query_graph(xx,self.edges,units,np.empty((0,2),dtype=np.int64))
        nb=precomputed_neighbors if precomputed_neighbors is not None else self.knn.kneighbors(x,n_neighbors=min(CFG['k'],len(self.x)),return_distance=False); n=len(self.x)
        edges=np.c_[nb.reshape(-1),np.repeat(np.arange(n,n+len(x)),nb.shape[1])]; return self.query_graph(np.concatenate([self.x,x]),np.concatenate([self.edges,edges]),np.arange(n,n+len(x))[:,None],edges)
    def query_graph(self,x,edges,units,new_edges):
        g=Graph.__new__(Graph);g.x=tensor(x);g.edges=edges;g.units=torch.as_tensor(units,device=DEVICE,dtype=torch.long);n=len(self.train.x); extra=len(x)-n
        if extra:
            # new query nodes only; neighbor indices refer to unchanged training graph
            tables=[]
            for k in CFG['fanout']:
                t=np.full((extra,k),-1,dtype=np.int64)
                if len(new_edges):
                    for s,d in new_edges:
                        row=t[int(d)-n];free=np.flatnonzero(row<0)
                        if len(free):row[free[0]]=s
                tables.append(t)
            g.tables=[torch.cat([a,torch.as_tensor(b,device=DEVICE)],0) for a,b in zip(self.train.tables,tables)]
        else:g.tables=self.train.tables
        return g

class Encoder(nn.Module):
    def __init__(self,d):
        super().__init__(); h=CFG['hidden']; self.l1=nn.Linear(d*2,h); self.l2=nn.Linear(h*2,h); self.drop=nn.Dropout(CFG['encoder_dropout'])
    @staticmethod
    def mean(values,mask): return (values*mask[...,None]).sum(-2)/mask.sum(-1,keepdim=True).clamp_min(1)
    def first(self,g,idx):
        a=g.tables[1][idx]; m=a>=0; q=g.x[a.clamp_min(0)]; return self.drop(F.relu(self.l1(torch.cat([g.x[idx],self.mean(q,m)],-1))))
    def forward(self,g,idx):
        a=g.tables[0][idx]; m=a>=0; unique,inv=torch.unique(torch.cat([idx,a.clamp_min(0).reshape(-1)]),return_inverse=True); v=self.first(g,unique); own=v[inv[:len(idx)]]; other=v[inv[len(idx):]].reshape(*a.shape,-1)
        return self.drop(F.relu(self.l2(torch.cat([own,self.mean(other,m)],-1))))
    def decision(self,g,x,idx):
        u=g.units[idx]; unique,inv=torch.unique(u.reshape(-1),return_inverse=True); z=self(g,unique)[inv].reshape(len(idx),-1); return torch.cat([z,x[idx]],1)

class Head(nn.Module):
    def __init__(self,d,rank=None):
        super().__init__(); h=CFG['hidden']; self.rank=rank
        if rank is None: self.first=nn.Linear(d,h)
        else: self.A=nn.Parameter(torch.randn(h,rank)*.03); self.B=nn.Parameter(torch.randn(rank,d)*.03); self.b=nn.Parameter(torch.zeros(h))
        self.last=nn.Linear(h,2); self.drop=nn.Dropout(CFG['head_dropout'])
    def forward(self,x):
        a=self.first(x) if self.rank is None else F.linear(F.linear(x,self.B),self.A,self.b)
        return self.last(self.drop(F.relu(a)))

def low_from_dense(dense,d):
    r=min(CFG['rank'],d,CFG['hidden']); m=Head(d,r).to(DEVICE)
    with torch.no_grad():
        u,s,v=torch.linalg.svd(dense.first.weight,full_matrices=False); m.A.copy_(u[:,:r]*s[:r].sqrt()); m.B.copy_(s[:r,None].sqrt()*v[:r]); m.b.copy_(dense.first.bias); m.last.load_state_dict(dense.last.state_dict())
    return m

def batches(n,shuffle=False):
    idx=torch.randperm(n,device=DEVICE) if shuffle else torch.arange(n,device=DEVICE)
    return idx.split(CFG['batch'])
def tensor(x): return torch.as_tensor(x,dtype=torch.float32,device=DEVICE)
def yt(y): return torch.as_tensor(y,dtype=torch.long,device=DEVICE)
def state(m): return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

@torch.no_grad()
def cache(enc,g,x,stochastic=False):
    enc.train(stochastic); return torch.cat([enc.decision(g,x,i) for i in batches(len(x))])
@torch.no_grad()
def logits(head,z,stochastic=False):
    head.train(stochastic); return torch.cat([head(z[i]) for i in batches(len(z))])
def probs(l): return l.double().softmax(-1)[:,1].cpu().numpy()

def fit_encoder(g,x,y,vg,vx,vy,out):
    seed_all(CFG['seed']); enc=Encoder(x.shape[1]).to(DEVICE); head=Head(CFG['hidden']*g.units.shape[1]+x.shape[1]).to(DEVICE)
    opt=torch.optim.AdamW(list(enc.parameters())+list(head.parameters()),lr=CFG['lr'],weight_decay=CFG['weight_decay']); w=1/torch.bincount(y,minlength=2).float(); w=w/w.mean(); hist=[]; best=None; start=0; ck=out/'encoder_progress.pt'; identity=digest(dict(run=RUN_HASH,route=str(out),component='encoder')); elapsed=0.
    if checkpoint_exists(ck):
        c=checked_load(ck,identity); elapsed=c.get('elapsed',0.); enc.load_state_dict(c['encoder']);head.load_state_dict(c['head']);opt.load_state_dict(c['optimizer']);hist=c['history'];best=c['best'];start=c['epoch']+1;restore_rng(c['rng'])
    for ep in range(start,CFG['epochs']):
        if best is not None and ep-best['epoch']>=CFG['patience']:break
        t0=time.perf_counter();enc.train();head.train(); losses=[]
        for idx in batches(len(y),True):
            opt.zero_grad(set_to_none=True); l=F.cross_entropy(head(enc.decision(g,x,idx)),y[idx],weight=w,label_smoothing=CFG['smoothing']);l.backward();opt.step();losses.append(float(l.detach()))
        with torch.no_grad():
            tl=logits(head,cache(enc,g,x)); vl=logits(head,cache(enc,vg,vx)); score=float(balanced_accuracy_score(vy.cpu().numpy(),vl.argmax(1).cpu().numpy())); hist.append(dict(epoch=ep+1,train_loss=float(np.mean(losses)),train_accuracy=float((tl.argmax(1)==y).float().mean()),validation_accuracy=float((vl.argmax(1)==vy).float().mean()),validation_balanced_accuracy=score,validation_nll=float(F.cross_entropy(vl,vy))))
        if best is None or score>best['score']: best=dict(score=score,epoch=ep+1,encoder=state(enc),head=state(head))
        sync();elapsed+=time.perf_counter()-t0;pt(ck,dict(identity=identity,elapsed=elapsed,epoch=ep,encoder=state(enc),head=state(head),optimizer=opt.state_dict(),history=hist,best=best,rng=rng_state()))
    enc.load_state_dict(best['encoder']);head.load_state_dict(best['head']);enc.eval();head.eval();csv(out/'learning_curves.csv',pd.DataFrame(hist));pt(out/'encoder_best.pt',best);js(out/'training_settings.json',dict(class_weights=w.cpu().tolist(),best_epoch=best['epoch'],training_seconds=elapsed,precision='FP32',selection='validation balanced accuracy',settings=CFG))
    return enc,head

def fit_head(head,z,y,out,name,weighted=False,vz=None,vy=None):
    seed_all(CFG['seed']+11);opt=torch.optim.AdamW(head.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay']);ck=out/f'{name}_progress.pt';start=0;hist=[];best=None;identity=digest(dict(run=RUN_HASH,route=str(out),component=name));elapsed=0.
    w=1/torch.bincount(y,minlength=2).float() if weighted else None
    if checkpoint_exists(ck):
        c=checked_load(ck,identity);elapsed=c['elapsed'];head.load_state_dict(c['head']);opt.load_state_dict(c['optimizer']);restore_rng(c['rng']);start=c['epoch']+1;hist=c['history'];best=c['best']
    assert vz is not None and vy is not None
    for ep in range(start,CFG['epochs']):
        if best is not None and ep+1-best['epoch']>CFG['patience']:break
        t0=time.perf_counter();head.train();ll=[]
        for i in batches(len(y),True):
            opt.zero_grad(set_to_none=True);loss=F.cross_entropy(head(z[i]),y[i],weight=w);loss.backward();opt.step();ll.append(float(loss.detach()))
        with torch.no_grad():
            vl=logits(head,vz);score=float(balanced_accuracy_score(vy.cpu().numpy(),vl.argmax(1).cpu().numpy()));hist.append(dict(epoch=ep+1,loss=float(np.mean(ll)),validation_balanced_accuracy=score,validation_nll=float(F.cross_entropy(vl,vy))))
        if best is None or score>best['score']:best=dict(score=score,epoch=ep+1,head=state(head))
        sync();elapsed+=time.perf_counter()-t0;pt(ck,dict(identity=identity,elapsed=elapsed,epoch=ep,head=state(head),optimizer=opt.state_dict(),rng=rng_state(),history=hist,best=best))
    head.load_state_dict(best['head']);head.eval();pt(out/f'{name}.pt',state(head));csv(out/f'{name}_learning.csv',pd.DataFrame(hist));js(out/f'{name}_training.json',dict(seconds=elapsed,best_epoch=best['epoch'],selection='validation balanced accuracy',class_weight=w.cpu().tolist() if w is not None else None));return head

def fit_forest(x,y,out):
    path=out/'random_forest_progress.joblib';identity=digest(dict(run=RUN_HASH,route=str(out),component='RF'))
    if path.exists():
        c=joblib.load(path);assert c['identity']==identity;rf=c['model'];elapsed=c['elapsed']
    else:
        rf=RandomForestClassifier(n_estimators=0,max_depth=12,n_jobs=2,random_state=CFG['seed'],class_weight={i:len(y)/(2*int((y==i).sum())) for i in (0,1)},warm_start=True);elapsed=0.
    for n in range(len(getattr(rf,'estimators_',[]))+20,CFG['rf_trees']+20,20):
        rf.n_estimators=min(n,CFG['rf_trees']);t=time.perf_counter();rf.fit(x,y);elapsed+=time.perf_counter()-t
        atomic(path,lambda p:joblib.dump(dict(identity=identity,model=rf,elapsed=elapsed),p,compress=1))
        if rf.n_estimators==CFG['rf_trees']:break
    return rf

# Shared frozen ReLU feature map; rank-16 orthonormal supervised/PCA projection.
# U(beta) = sum binary logistic losses + ||beta||^2/(2*prior_variance).
# In q coordinates beta = MAP + T q, T T^T = inverse MAP Hessian.
# Fixed Taylor control variates: exact linear term; quadratic term for small heads.
# Certainty stratum + independent stratified SRSWOR residual estimates.
# Full covariance compensation in the symmetric SGHMC drift/kick/OU/kick/drift.
# Covariance is estimated from the same minibatch: finite-step approximation,
# not an exact transition kernel. Independent full-batch MH-corrected HMC is
# used ONLY for internal reference verification; all reported draws are SGHMC.

def save_npz(path,**kw):
    with open(path,'wb') as f: np.savez_compressed(f,**kw)

class FixedBasis:
    def __init__(self,base,z):
        self.weight=base.first.weight.detach().double().clone();self.bias=base.first.bias.detach().double().clone()
        h=self.hidden(z);self.mean=h.mean(0);self.scale=h.std(0,unbiased=False).clamp_min(1e-4)
        a=(h-self.mean)/self.scale
        # Preserve the pretrained decision direction exactly in the reduced span.
        w=(base.last.weight[1]-base.last.weight[0]).detach().double()*self.scale
        if float(w.norm())<1e-12:raise ValueError('Degenerate pretrained decision direction')
        u=w/w.norm();res=a-(a@u)[:,None]*u
        # Eigenspace computed only on the training subset; orthogonalize explicitly.
        _,v=torch.linalg.eigh(res.T@res/len(a));cols=[u]
        for candidate in v.flip(1).T:
            q=candidate.clone()
            for c in cols:q-=c*(c@q)
            if q.norm()>1e-7:cols.append(q/q.norm())
            if len(cols)==min(CFG['rank'],a.shape[1]):break
        self.basis=torch.stack(cols,1);assert torch.allclose(self.basis.T@self.basis,torch.eye(len(cols),device=z.device,dtype=torch.float64),atol=1e-8,rtol=0)
        assert torch.allclose(self.basis@(self.basis.T@w),w,atol=1e-8,rtol=1e-8)
    def hidden(self,z):return F.relu(F.linear(z.double(),self.weight,self.bias))
    def design(self,z,reduced):
        a=(self.hidden(z)-self.mean)/self.scale
        if reduced:a=a@self.basis
        return torch.cat([a,torch.ones((len(a),1),device=a.device,dtype=a.dtype)],1)
    def payload(self):return {k:v.cpu() for k,v in vars(self).items()}
    @classmethod
    def restore(cls,p):
        obj=cls.__new__(cls);obj.__dict__.update({k:v.to(DEVICE) for k,v in p.items()});return obj

class LinearHead:
    def __init__(self,basis,reduced):self.basis=basis;self.reduced=reduced
    def design(self,z):return self.basis.design(z,self.reduced)
    @property
    def dim(self):return (self.basis.basis.shape[1] if self.reduced else self.basis.weight.shape[0])+1

class LogisticForce:
    def __init__(self,x,y):
        self.x=x.double();self.y=y.double();self.n,self.d=x.shape;self.pv=float(CFG['prior_variance']);self.dev=x.device
    def loss_grad(self,beta):
        logits=self.x@beta
        return (F.softplus(logits)-self.y*logits).sum()+beta.square().sum()/(2*self.pv), self.x.T@(torch.sigmoid(logits)-self.y)+beta/self.pv
    def setup(self,beta=None):
        from scipy.optimize import minimize
        if beta is None:
            def obj(a):
                l,g=self.loss_grad(torch.as_tensor(a,device=self.dev,dtype=torch.float64));return float(l),g.cpu().numpy()
            fit=minimize(obj,np.zeros(self.d),jac=True,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-14,gtol=1e-8,maxls=50))
            beta=torch.as_tensor(fit.x,device=self.dev,dtype=torch.float64)
        self.map=beta;self.l0=self.x@beta;self.p0=torch.sigmoid(self.l0);self.w0=self.p0*(1-self.p0)
        H=self.x.T@(self.w0[:,None]*self.x)+torch.eye(self.d,device=self.dev,dtype=torch.float64)/self.pv
        L=torch.linalg.cholesky(H);self.T=torch.linalg.solve_triangular(L.T,torch.eye(self.d,device=self.dev,dtype=torch.float64),upper=True)
        self.H=H;self.whiten_error=float((self.T.T@H@self.T-torch.eye(self.d,device=self.dev,dtype=torch.float64)).abs().max())
        self.prepare_cv()
        assert self.whiten_error<1e-7 and float(self.g0.norm())<.05, f'MAP/whitening check: {self.g0.norm().item()}, {self.whiten_error}'
        return self
    def prepare_cv(self):
        self.Xw=self.x@self.T;self.g0=self.T.T@self.loss_grad(self.map)[1]
        self.eye=torch.eye(self.d,device=self.dev,dtype=torch.float64)
        self.c2=.5*self.w0*(1-2*self.p0);self.Q=None
        if self.d<=SCFG['quadratic_cv_max_dim']:
            # Q_abc = sum_i c2_i X_ia X_ib X_ic, computed once, in chunks.
            qmat=torch.zeros((self.d,self.d*self.d),device=self.dev,dtype=torch.float64)
            for a in range(0,self.n,1024):
                x=self.Xw[a:a+1024];c=self.c2[a:a+1024]
                outer=(x[:,:,None]*x[:,None,:]*c[:,None,None]).reshape(len(x),-1)
                qmat+=x.T@outer
            self.Q=qmat.reshape(self.d,self.d,self.d)
        # Leverage-only strata are frozen before sampling. The norm power is
        # proportional to a uniform Taylor remainder bound in whitened space.
        self.leverage=self.Xw.norm(dim=1).clamp_min(1e-15).pow(4 if self.Q is not None else 3)
        self.order=torch.argsort(self.leverage,descending=True,stable=True);self.plans={}
    def beta(self,q):return self.map+self.T@q
    def cv(self,q):
        result=self.g0+q
        if self.Q is not None:result=result+torch.einsum('ijk,j,k->i',self.Q,q,q)
        return result
    def residual(self,q,idx=None):
        if idx is None:x,p,w,l,c=self.Xw,self.p0,self.w0,self.l0,self.c2
        else:x,p,w,l,c=self.Xw[idx],self.p0[idx],self.w0[idx],self.l0[idx],self.c2[idx]
        delta=x@q;res=torch.sigmoid(l+delta)-p-w*delta
        if self.Q is not None:res=res-c*delta.square()
        return x*res[:,None]
    def full(self,q):return self.T.T@self.loss_grad(self.beta(q))[1]
    def plan(self,b):
        b=int(b);assert 2<=b<self.n
        if b in self.plans:return self.plans[b]
        # Reserve at most half the budget for the largest-leverage records.
        # Every remaining stratum has positive inclusion probability.
        nc=min(int(SCFG['certainty_fraction']*self.n),b//2,max(0,b-2))
        certain=self.order[:nc];rest=self.order[nc:];remaining=b-nc
        ng=min(SCFG['strata'],remaining//2,len(rest)//2);ng=max(1,ng)
        groups=list(torch.tensor_split(rest,ng));sizes=np.array([len(g) for g in groups],int)
        counts=np.minimum(sizes,2);left=remaining-int(counts.sum());assert left>=0
        # Bounded Neyman-style allocation based on fixed remainder bounds.
        weights=np.array([float(self.leverage[g].mean())*len(g) for g in groups]);weights=np.maximum(weights,1e-30)
        while left:
            eligible=counts<sizes
            assert eligible.any()
            w=weights*eligible;quota=left*w/w.sum();add=np.minimum(sizes-counts,np.floor(quota).astype(int))
            if not add.sum():add[int(np.argmax(np.where(eligible,quota,-1)))]=1
            counts+=add;left-=int(add.sum())
        assert nc+int(counts.sum())==b and np.all(counts>=np.minimum(sizes,2))
        plan=(certain,[(g,int(m)) for g,m in zip(groups,counts)])
        self.plans[b]=plan;return plan
    def plan_report(self,b):
        c,gs=self.plan(b);return dict(batch=int(b),population=self.n,certainty=len(c),strata=[dict(population=len(g),sample=m,inclusion_probability=m/len(g)) for g,m in gs],control_variate_order=2 if self.Q is not None else 1)
    def stochastic(self,q,b,gen):
        certain,groups=self.plan(b);g=self.cv(q);parts=[]
        if len(certain):g=g+self.residual(q,certain).sum(0)
        for ids,m in groups:
            N=len(ids);sel=ids if m==N else ids[torch.randperm(N,device=self.dev,generator=gen)[:m]]
            r=self.residual(q,sel);mean=r.mean(0);g=g+N*mean
            if m<N:
                # Unbiased covariance of the stratified total: N_h²(1-m_h/N_h) S_h/m_h.
                parts.append((r-mean)*np.sqrt(N*N*(1-m/N)/(m*(m-1))))
        if parts:
            a=torch.cat(parts,0);cov=a.T@a
        else:cov=torch.zeros_like(self.eye)
        return g,cov
    def audit(self,q,b):
        _,groups=self.plan(b);cov=torch.zeros_like(self.eye)
        for ids,m in groups:
            N=len(ids)
            if m==N:continue
            r=self.residual(q,ids);r=r-r.mean(0)
            cov+=N*N*(1-m/N)/(m*(N-1))*(r.T@r)
        return cov

@torch.no_grad()
def sgh_step(force,q,v,h,friction,b,gen,full=False):
    mid=q+.5*h*v;a=float(np.exp(-friction*h));k=.5*h*(1+a);ou=-np.expm1(-2*friction*h)
    if full:g=force.full(mid);cov=torch.zeros_like(force.eye)
    else:g,cov=force.stochastic(mid,b,gen)
    ratio=(k*k/ou)*cov;ratio=(ratio+ratio.T)*.5
    if not torch.isfinite(g).all() or not torch.isfinite(ratio).all():raise FloatingPointError('Nonfinite stochastic force or covariance')
    diag=float(ratio.diag().max());trace=float(ratio.trace())
    # Keep the existing budgets; no eigenvalue clipping, gradient clipping or silent retries.
    # A Cholesky test of limit*I-ratio checks the full spectral budget.
    if diag>=SCFG['noise_diag_limit']:raise FloatingPointError(f'Noise diagonal budget: {diag:.6g}')
    if not full:
        _,info=torch.linalg.cholesky_ex(SCFG['noise_spectral_limit']*force.eye-ratio)
        if int(info):raise FloatingPointError(f'Noise spectral budget: {float(torch.linalg.eigvalsh(ratio)[-1]):.6g}')
    L,info=torch.linalg.cholesky_ex(ou*(force.eye-ratio))
    if int(info):raise FloatingPointError('Invalid compensated diffusion covariance')
    v=a*v-k*g+L@torch.randn(q.shape,device=q.device,dtype=q.dtype,generator=gen)
    q=mid+.5*h*v
    if not torch.isfinite(q).all() or not torch.isfinite(v).all() or float(q.norm())>SCFG['max_q_rms']*np.sqrt(len(q)):raise FloatingPointError('Unstable whitened position or momentum')
    return q,v,mid,diag,trace

@torch.no_grad()
def posterior_prob(head,z,arr):
    x=head.design(z);flat=arr.reshape(-1,arr.shape[-1]);total=torch.zeros(len(x),device=x.device,dtype=torch.float64)
    for i in range(0,len(flat),128):
        w=torch.as_tensor(flat[i:i+128],device=x.device,dtype=x.dtype)
        for j in range(0,len(x),2048):total[j:j+2048]+=torch.sigmoid(x[j:j+2048]@w.T).sum(1)
    return (total/len(flat)).cpu().numpy()

def diagnostics(arr,pp,ll):
    data=dict(coefficient=arr,predictive_probability=pp,log_likelihood=ll)
    idata=az.from_dict(posterior=data) if int(az.__version__.split('.')[0])<1 else az.from_dict({'posterior':data})
    s=az.summary(idata,kind='diagnostics',round_to='none');s.index=s.index.astype(str)
    s['quantity']=np.where(s.index.str.startswith('coefficient'), 'coefficient',np.where(s.index.str.startswith('predictive_probability'),'predictive','log_likelihood'))
    # All coefficients and predictive probes must pass; constant probes are not silently discarded.
    cols=['r_hat','ess_bulk','ess_tail','mcse_mean','mcse_sd'];valid=bool(np.isfinite(s[cols].to_numpy()).all())
    def group(g):
        ok=bool(len(g) and np.isfinite(g[cols].to_numpy()).all());r=float(g.r_hat.max()) if ok else None;e=float(g[['ess_bulk','ess_tail']].min().min()) if ok else None
        return dict(monitored=len(g),max_rhat=r,min_ess=e,diagnostics_pass=bool(ok and r<=CFG['rhat_target'] and e>=CFG['ess_target']))
    result=group(s);result.update({k:group(s[s.quantity==k]) for k in ('coefficient','predictive','log_likelihood')});return s,result

class SamplerHold(RuntimeError):pass

def generator(seed,device):return torch.Generator(device=device).manual_seed(seed)

def audit_ratio(force,q,h,friction,b):
    a=np.exp(-friction*h);k=.5*h*(1+a);r=k*k*force.audit(q,b)/(1-a*a)
    return float(r.diag().max()),float(torch.linalg.eigvalsh(r)[-1]),float(r.trace())

@torch.no_grad()
def pilot(force,h,b,friction,seed,full=False):
    gen=generator(seed,force.dev);q=torch.randn(force.d,device=force.dev,dtype=torch.float64,generator=gen)*SCFG['init_scale'];v=torch.randn(q.shape,device=q.device,dtype=q.dtype,generator=gen)
    start=q.clone();maxdiag=0.;maxspectral=0.;maxtrace=0.
    for j in range(SCFG['pilot_steps']):
        q,v,mid,_,_=sgh_step(force,q,v,h,friction,b,gen,full)
        if not full and (j%20==0 or j==SCFG['pilot_steps']-1):
            a,s,t=audit_ratio(force,mid,h,friction,b);maxdiag=max(maxdiag,a);maxspectral=max(maxspectral,s);maxtrace=max(maxtrace,t)
            if s>=SCFG['noise_spectral_limit']:raise FloatingPointError(f'Full residual covariance spectral ratio {s:.4g}')
    return dict(step=h,batch=b,friction=friction,full_batch=full,status='PASS',displacement=float((q-start).norm()/np.sqrt(force.d)),max_noise_diag=maxdiag,max_noise_spectral=maxspectral,max_noise_trace=maxtrace)

@torch.no_grad()
def chain_run(force,probe_x,probe_y,ll_x,ll_y,root,identity,h,b,friction,chain,limit):
    ck=root/f'chain_{chain}_progress.pt';gen=generator(7100+10000*(CFG['seed']-42)+chain,force.dev);q=torch.randn(force.d,device=force.dev,dtype=torch.float64,generator=gen)*SCFG['init_scale'];v=torch.randn(force.d,device=force.dev,dtype=torch.float64,generator=gen)
    arr=[];pp=[];ll=[];audit=[];start=0;elapsed=0.
    if checkpoint_exists(ck):
        c=checked_load(ck,identity);q=c['q'].to(force.dev);v=c['v'].to(force.dev);gen.set_state(c['rng']);arr=list(c['draws']);pp=list(c['pp']);ll=list(c['ll']);audit=list(c['audit']);start=c['iteration'];elapsed=c['seconds'];assert start>=0 and len(arr)==max(0,(start-SCFG['burn'])//SCFG['retain_every'])
        print('Chain',chain,'resumed at',start,flush=True)
    begin=time.perf_counter()
    def save(j):
        pt(ck,dict(identity=identity,iteration=j,q=q.cpu(),v=v.cpu(),rng=gen.get_state().cpu(),draws=np.asarray(arr),pp=np.asarray(pp),ll=np.asarray(ll),audit=audit,seconds=elapsed+time.perf_counter()-begin))
    for j in range(start+1,limit+1):
        try:
            q,v,mid,diag,tr=sgh_step(force,q,v,h,friction,b,gen)
            if j%SCFG['audit_every']==0 or j==1:
                a,s,t=audit_ratio(force,mid,h,friction,b);audit.append(dict(iteration=j,exact_noise_diag=a,exact_noise_spectral=s,exact_noise_trace=t,estimated_noise_diag=diag,estimated_noise_trace=tr))
                if s>=SCFG['noise_spectral_limit']:raise FloatingPointError(f'Noise spectral budget exceeded: {s}')
        except FloatingPointError as e:
            pt(root/f'chain_{chain}_failure_state.pt',dict(iteration=j,q=q.cpu(),v=v.cpu(),rng=gen.get_state().cpu(),step=h,batch=b,reason=str(e)));raise
        if j>SCFG['burn'] and (j-SCFG['burn'])%SCFG['retain_every']==0:
            beta=force.beta(q);arr.append(beta.cpu().numpy().copy());pp.append(torch.sigmoid(probe_x@beta).cpu().numpy());l=ll_x@beta;ll.append(float((ll_y*l-F.softplus(l)).sum()))
        if j%SCFG['checkpoint_every']==0 or j==limit:save(j)
        if j%1000==0:print('Chain',chain,'iteration',j,'/',limit,flush=True)
    return np.asarray(arr),np.asarray(pp),np.asarray(ll),audit,elapsed+time.perf_counter()-begin

@torch.no_grad()
def hmc_reference_step(force,q,h,gen):
    """Full-batch MH-corrected HMC for internal verification only."""
    p=torch.randn(q.shape,device=q.device,dtype=q.dtype,generator=gen)
    old_u,old_g=force.loss_grad(force.beta(q));p0=p.clone();proposal=q.clone()
    L=int(torch.randint(5,13,(1,),device=q.device,generator=gen).item())
    p=p-.5*h*(force.T.T@old_g)
    for k in range(L):
        proposal=proposal+h*p
        u,g=force.loss_grad(force.beta(proposal))
        p=p-(.5 if k==L-1 else 1.)*h*(force.T.T@g)
    delta=old_u+.5*p0.square().sum()-u-.5*p.square().sum()
    loga=min(0.,float(delta)) if bool(torch.isfinite(delta)) else -float('inf')
    accept=bool(float(torch.rand((),device=q.device,dtype=q.dtype,generator=gen).log())<loga)
    return (proposal if accept else q),accept,float(np.exp(loga))

@torch.no_grad()
def reference_chain(force,px,lx,ly,root,identity,ch,limit):
    ck=root/f'reference_chain_{ch}_progress.pt';gen=generator(9300+ch,force.dev)
    q=torch.randn(force.d,device=force.dev,dtype=torch.float64,generator=gen)*SCFG['init_scale'];h=float(SCFG['reference_step']);burn=SCFG['reference_burn'];start=0
    arr=[];pp=[];ll=[];accepted=0;elapsed=0.;warm_accept=0
    if checkpoint_exists(ck):
        c=checked_load(ck,identity);q=c['q'].to(force.dev);gen.set_state(c['rng']);h=c['step'];start=c['iteration'];arr=list(c['draws']);pp=list(c['pp']);ll=list(c['ll']);accepted=c['accepted'];warm_accept=c['warm_accept'];elapsed=c['seconds'];assert len(arr)==max(0,start-burn)
        print('Internal reference chain',ch,'resumed at',start,flush=True)
    begin=time.perf_counter()
    def save(j):
        pt(ck,dict(identity=identity,iteration=j,q=q.cpu(),rng=gen.get_state().cpu(),step=h,draws=np.asarray(arr),pp=np.asarray(pp),ll=np.asarray(ll),accepted=accepted,warm_accept=warm_accept,seconds=elapsed+time.perf_counter()-begin))
    for j in range(start+1,limit+1):
        q,a,prob=hmc_reference_step(force,q,h,gen)
        if j<=burn:
            warm_accept+=int(a)
            # Warmup-only adaptation, fixed step for all retained draws.
            h=float(np.clip(h*np.exp((prob-.85)/np.sqrt(j+20)),.015,.35))
        else:
            accepted+=int(a);beta=force.beta(q);arr.append(beta.cpu().numpy().copy());pp.append(torch.sigmoid(px@beta).cpu().numpy());l=lx@beta;ll.append(float((ly*l-F.softplus(l)).sum()))
        if j%SCFG['checkpoint_every']==0 or j==limit:save(j)
        if j%1000==0:print('Internal reference chain',ch,'iteration',j,'/',limit,flush=True)
    return np.asarray(arr),np.asarray(pp),np.asarray(ll),accepted/max(1,len(arr)),h,elapsed+time.perf_counter()-begin


def reference_posterior(force,px,lx,ly,root,identity):
    """Never supply these draws to manuscript predictions or SGHMC initialization."""
    ref=root/'internal_reference';ref.mkdir(exist_ok=True);drawfile=ref/'reference_posterior.npz';done=ref/'COMPLETE.json';report=ref/'reference_summary.json';ident=digest(dict(identity=identity,reference='mh_hmc',config=SCFG))
    if done.exists():
        c=checked_json(done);assert c['identity']==ident and c['sha']==file_sha(drawfile) and c['report_sha']==file_sha(report)
        with np.load(drawfile,allow_pickle=False) as f:arr,pp,ll=f['draws'],f['probability_probe'],f['log_likelihood_probe']
        s,_=diagnostics(arr,pp,ll);return arr,pp,ll,s,checked_json(report)
    for limit in SCFG['reference_limits']:
        cs=[reference_chain(force,px,lx,ly,ref,ident,ch,limit) for ch in range(CFG['chains'])]
        n=min(len(c[0]) for c in cs);arr=np.stack([c[0][:n] for c in cs]);pp=np.stack([c[1][:n] for c in cs]);ll=np.stack([c[2][:n] for c in cs]);s,diag=diagnostics(arr,pp,ll)
        rep=dict(method='full-batch MH-corrected HMC; internal reference only',diagnostics=diag,retained_per_chain=n,acceptance=[c[3] for c in cs],step_sizes=[c[4] for c in cs],seconds=sum(c[5] for c in cs))
        csv(ref/'reference_diagnostics.csv',s.rename_axis('parameter').reset_index());js(report,rep);atomic(drawfile,lambda p:save_npz(p,draws=arr,probability_probe=pp,log_likelihood_probe=ll))
        print('Internal reference: Rhat',diag['max_rhat'],'ESS',diag['min_ess'],flush=True)
        if diag['diagnostics_pass'] and min(rep['acceptance'])>=.60:
            js(done,dict(identity=ident,sha=file_sha(drawfile),report_sha=file_sha(report)));return arr,pp,ll,s,rep
    raise SamplerHold('NF primary internal full-batch reference did not pass its diagnostic gate; SGHMC comparison deferred')


def compare_reference(arr,pp,ll,s,ref):
    ra,rp,rl,rs,_=ref;rows=[]
    for name,a,b in [('coefficient',arr,ra),('predictive_probability',pp,rp),('log_likelihood',ll,rl)]:
        if a.ndim==2:a=a[...,None];b=b[...,None]
        labels=[str(k) for k in s.index if str(k).startswith(name)]
        assert len(labels)==a.shape[-1]==b.shape[-1]
        for k in range(a.shape[-1]):
            label=name if a.shape[-1]==1 and name in labels else f'{name}[{k}]'
            assert label in s.index and label in rs.index, f'Diagnostic name mismatch: {label}'
            aa=a[...,k].ravel();bb=b[...,k].ravel();ma,mb=float(aa.mean()),float(bb.mean());sa,sb=float(aa.std(ddof=1)),float(bb.std(ddof=1))
            m_mcse=float(np.hypot(s.loc[label,'mcse_mean'],rs.loc[label,'mcse_mean']));s_mcse=float(np.hypot(s.loc[label,'mcse_sd'],rs.loc[label,'mcse_sd']))
            # Practical floors for predictive probabilities; MC error allowance otherwise.
            floor=.002 if name=='predictive_probability' else 1e-10
            mt=max(floor,SCFG['reference_mean_sd_tol']*sb,SCFG['reference_mcse_multiplier']*m_mcse);st=max(floor,SCFG['reference_sd_rel_tol']*sb,SCFG['reference_mcse_multiplier']*s_mcse)
            good=bool(np.isfinite([ma,mb,sa,sb,mt,st]).all() and abs(ma-mb)<=mt and abs(sa-sb)<=st)
            rows.append(dict(quantity=label,sg_mean=ma,reference_mean=mb,sg_sd=sa,reference_sd=sb,mean_abs_difference=abs(ma-mb),sd_abs_difference=abs(sa-sb),mean_tolerance=mt,sd_tolerance=st,pass_check=good))
    frame=pd.DataFrame(rows);return frame,bool(frame.pass_check.all())


def fit_sampler(head,z,y,vz,vy,out,name,identity):
    root=out/name;root.mkdir(parents=True,exist_ok=True);done=root/'COMPLETE.json';drawfile=out/f'{name}_draws.npz';reportfile=out/f'{name}_sampler.json'
    if done.exists():
        c=checked_json(done);assert c['identity']==identity and c['sha']==file_sha(drawfile) and c['report_sha']==file_sha(reportfile)
        with np.load(drawfile,allow_pickle=False) as f:return f['draws'],checked_json(reportfile)
    x=head.design(z);vx=head.design(vz);force=LogisticForce(x,y);ref_path=root/'force_reference.pt';t0=time.perf_counter()
    if ref_path.exists():
        c=checked_load(ref_path,identity);force.setup(c['map'].to(DEVICE));reference_seconds=c['reference_seconds'];force.T=c['T'].to(DEVICE);force.prepare_cv()
    else:
        force.setup();reference_seconds=time.perf_counter()-t0;pt(ref_path,dict(identity=identity,map=force.map.cpu(),T=force.T.cpu(),reference_seconds=reference_seconds))
    js(root/'geometry.json',dict(dimension=force.d,n=force.n,whitening_error=force.whiten_error,map_gradient_norm=float(force.g0.norm()),hessian_condition=float(torch.linalg.cond(force.H)),prior_variance=force.pv,control_variate_order=2 if force.Q is not None else 1))
    rr=np.random.default_rng(42);yy=vy.cpu().numpy();indices=np.concatenate([rr.choice(np.flatnonzero(yy==c),min(16,int((yy==c).sum())),replace=False) for c in (0,1)])
    li=np.concatenate([rr.choice(np.flatnonzero(yy==c),min(128,int((yy==c).sum())),replace=False) for c in (0,1)]);px=vx[indices];py=vy[indices];lx=vx[li];ly=vy[li].double()
    js(root/'probe_indices.json',dict(predictive_validation_indices=indices.tolist(),log_likelihood_validation_indices=li.tolist()))
    # Reference is required for the first low-rank sampler, not a replacement inference method.
    use_reference=name=='low_rank' and out.parent.name=='primary' and out.parent.parent.name=='NF' and CFG['seed']==42
    ref=reference_posterior(force,px,lx,ly,root,identity) if use_reference else None
    trials_path=root/'candidate_trials.json';trials=checked_json(trials_path) if trials_path.exists() else []
    attempts_path=root/'attempts.json';attempts=checked_json(attempts_path) if attempts_path.exists() else []
    # Start with useful minibatch fractions, then reach smaller integration steps.
    # Max 80% of records per stochastic update; no full-batch fallback for SGHMC.
    schedule=[(2048,.15),(4096,.15),(4096,.08),(8192,.15),(8192,.08),(12000,.15),(12000,.08),(16000,.15),(16000,.08),(8192,.04),(12000,.04),(16000,.04),(16000,.02),(16000,.01)]
    preferred=PREFERRED.get((out.parent.parent.name,out.parent.name,name))
    if preferred is not None:
        first=[preferred]+([(16000,.04)] if (out.parent.parent.name,name)==('CIC','dense') else [])
        schedule=list(dict.fromkeys(first+schedule))
    # Honour shortened synthetic-test settings and explicit configured budget.
    bmax=min(force.n-1,max(2,int(.8*force.n)));schedule=list(dict.fromkeys((min(b,bmax),h) for b,h in schedule if b in SCFG['batches'] and h in SCFG['steps']))
    if not schedule:schedule=list(dict.fromkeys((min(b,bmax),h) for b in SCFG['batches'] for h in SCFG['steps']))
    if force.n<3 or not schedule:raise SamplerHold('No genuine stochastic candidate available')
    friction=SCFG['friction'];best=None;gate=False
    for ci,(b,h) in enumerate(schedule):
        # Persistent trial results keyed by exact configuration and actual production seeds.
        prior=next((t for t in trials if t.get('candidate')==ci),None)
        if prior is None:
            tr=dict(candidate=ci,step=h,batch=b,friction=friction,allocation=force.plan_report(b),init_scale=SCFG['init_scale'],chain_seeds=[7100+10000*(CFG['seed']-42)+c for c in range(CFG['chains'])],full_batch=False)
            try:
                tr['chains']=[pilot(force,h,b,friction,7100+10000*(CFG['seed']-42)+c) for c in range(CFG['chains'])];tr['status']='PASS'
            except FloatingPointError as e:tr.update(status='FAIL',reason=str(e))
            trials.append(tr);js(trials_path,trials);print(name,'candidate',ci,'batch',b,'step',h,'trial',tr['status'],flush=True)
        else:tr=prior
        if tr['status']!='PASS':continue
        cr=root/f'candidate_{ci}';cr.mkdir(exist_ok=True);ident=digest(dict(identity=identity,h=h,b=b,friction=friction,allocation=force.plan_report(b)))
        previous=next((a for a in attempts if a['candidate']==ci),None)
        if previous is not None and previous['status']=='FAIL':continue
        if previous is not None and previous['status'] in ('HOLD','PASS'):
            # Reuse finished candidate's diagnostic evidence after an interruption.
            rep=checked_json(cr/'diagnostic_summary.json');s=pd.read_csv(cr/'diagnostics.csv',index_col='parameter')
            with np.load(cr/'diagnostic_probes.npz',allow_pickle=False) as f:arr,pp,ll=f['draws'],f['probability_probe'],f['log_likelihood_probe']
            gate=bool(rep['sampler_gate'])
            if best is None or gate or (rep['diagnostics']['max_rhat'] is not None and (best[4]['diagnostics']['max_rhat'] is None or rep['diagnostics']['max_rhat']<best[4]['diagnostics']['max_rhat'])):best=(arr,pp,ll,s,rep)
            if gate:break
            continue
        if sum(a['status']=='HOLD' for a in attempts)>=SCFG['max_long_candidates']:break
        try:
            for limit in SCFG['dense_limits'] if name=='dense' else SCFG['low_limits']:
                cs=[chain_run(force,px,py,lx,ly,cr,ident,h,b,friction,ch,limit) for ch in range(CFG['chains'])]
                n=min(len(c[0]) for c in cs);arr=np.stack([c[0][:n] for c in cs]);pp=np.stack([c[1][:n] for c in cs]);ll=np.stack([c[2][:n] for c in cs]);s,diag=diagnostics(arr,pp,ll)
                noise=max(a['exact_noise_spectral'] for c in cs for a in c[3]);ref_ok=not use_reference
                if ref is not None and diag['diagnostics_pass']:
                    comparison,ref_ok=compare_reference(arr,pp,ll,s,ref);csv(cr/'internal_reference_comparison.csv',comparison)
                gate=bool(diag['diagnostics_pass'] and noise<SCFG['noise_spectral_limit'] and ref_ok)
                rep=dict(sampler_gate=gate,diagnostics=diag,step=h,batch=b,friction=friction,iterations_per_chain=SCFG['burn']+n*SCFG['retain_every'],retained_per_chain=n,sampled_parameters=force.d,sampling_seconds=sum(c[4] for c in cs),reference_seconds=reference_seconds,internal_reference_seconds=ref[4]['seconds'] if ref else 0.,internal_reference_required=use_reference,internal_reference_pass=bool(ref_ok) if use_reference else None,internal_reference_assessed=bool(ref is not None and diag['diagnostics_pass']),max_noise_spectral_ratio=noise,finite_step_approximation=True,projection_fixed=True,allocation=force.plan_report(b),initialization_scale=SCFG['init_scale'],noise_compensation='full sample covariance')
                csv(cr/'diagnostics.csv',s.rename_axis('parameter').reset_index());js(cr/'diagnostic_summary.json',rep);csv(cr/'noise_audit.csv',pd.DataFrame([dict(chain=j,**a) for j,c in enumerate(cs) for a in c[3]]));atomic(cr/'diagnostic_probes.npz',lambda p:save_npz(p,draws=arr,probability_probe=pp,log_likelihood_probe=ll))
                print(name,'candidate',ci,'draws/chain',n,'Rhat',diag['max_rhat'],'ESS',diag['min_ess'],'reference',rep['internal_reference_pass'],flush=True)
                if gate:break
            attempts.append(dict(candidate=ci,status='PASS' if gate else 'HOLD',step=h,batch=b))
            if best is None or gate or (diag['max_rhat'] is not None and (best[4]['diagnostics']['max_rhat'] is None or diag['max_rhat']<best[4]['diagnostics']['max_rhat'])):best=(arr,pp,ll,s,rep)
        except FloatingPointError as e:
            attempts.append(dict(candidate=ci,status='FAIL',reason=str(e),step=h,batch=b));gate=False
        js(attempts_path,attempts)
        if gate:break
    js(attempts_path,attempts)
    if best is None:raise SamplerHold(f'{name}: all attempted stochastic candidates unstable or unavailable')
    arr,pp,ll,s,rep=best;rep['attempts']=attempts;rep['selected_candidate']=next((a['candidate'] for a in attempts if a['batch']==rep['batch'] and a['step']==rep['step']),None)
    atomic(drawfile,lambda p:save_npz(p,draws=arr));atomic(out/f'{name}_diagnostic_probes.npz',lambda p:save_npz(p,draws=arr,probability_probe=pp,log_likelihood_probe=ll));csv(out/f'{name}_diagnostics.csv',s.rename_axis('parameter').reset_index());js(reportfile,rep)
    if rep['sampler_gate']:js(done,dict(identity=identity,sha=file_sha(drawfile),report_sha=file_sha(reportfile)))
    return arr,rep

def evaluate(y,p,df,out,model,split,rank_score=None,operating_threshold=None):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=np.float64);assert len(y)==len(p)==len(df) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all();score=p if rank_score is None else np.asarray(rank_score,dtype=np.float64);assert np.isfinite(score).all();pred=((p>.5) if rank_score is None else (score>0)).astype(int);tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel();n=len(y);acc=accuracy_score(y,pred);assert np.isclose(acc,(tn+tp)/n)
    f1=f1_score(y,pred,zero_division=0);assert np.isclose(f1,2*tp/max(1,2*tp+fp+fn)); assert np.isclose(acc,((tn+fp)*tn/max(1,tn+fp)+(tp+fn)*tp/max(1,tp+fn))/n)
    q=np.clip(p,1e-12,1-1e-12);entropy=-q*np.log(q)-(1-q)*np.log1p(-q);err=(pred!=y).astype(int)
    b=np.minimum((p*10).astype(int),9); bins=[]
    for j in range(10):
        ix=b==j; count=int(ix.sum());mean=float(p[ix].mean()) if count else None;freq=float(y[ix].mean()) if count else None;bins.append(dict(bin=j,count=count,mean_probability=mean,attack_frequency=freq,gap=abs(mean-freq) if count else None))
    gaps=[r for r in bins if r['count']];ece=sum(r['count']*r['gap'] for r in gaps)/n;mce=max(r['gap'] for r in gaps); assert ece<=mce+1e-12
    def curves(target,score,prefix):
        if len(np.unique(target))<2:return (None,None,None)
        f,t,th=roc_curve(target,score,drop_intermediate=False);a=roc_auc_score(target,score);ap=average_precision_score(target,score);pr,rec,thr=precision_recall_curve(target,score); idx=np.searchsorted(t,.95,side='left');
        if t[idx]==.95 or idx==0: f95=f[idx]
        else: f95=f[idx-1]+(.95-t[idx-1])/(t[idx]-t[idx-1])*(f[idx]-f[idx-1])
        assert a<=1-.05*f95+1e-10,(a,f95)
        csv(out/f'{model}_{split}_{prefix}_roc.csv',pd.DataFrame(dict(fpr=f,tpr=t,threshold=th)));csv(out/f'{model}_{split}_{prefix}_pr.csv',pd.DataFrame(dict(precision=pr,recall=rec,threshold=np.r_[thr,np.nan])));return float(a),float(ap),float(f95)
    a,ap,_=curves(y,score,'attack');ra,rap,rf=curves(err,entropy,'error');
    csv(out/f'{model}_{split}_predictions.csv',pd.DataFrame(dict(row_id=df._id.to_numpy(),family=df._family.to_numpy(),original_label=df._raw_label.to_numpy(),y=y,p_attack=p,ranking_score=score,ranking_score_type='logit_margin' if rank_score is not None else 'probability',pred=pred,entropy=entropy,error=err,operating_pred=(p>=operating_threshold).astype(int) if operating_threshold is not None else pred)))
    csv(out/f'{model}_{split}_reliability.csv',pd.DataFrame(bins));return dict(model=model,split=split,n=n,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),accuracy=float(acc),balanced_accuracy=float(balanced_accuracy_score(y,pred)),benign_recall=float(tn/max(1,tn+fp)),mcc=float(matthews_corrcoef(y,pred)),operating_threshold=operating_threshold,operating_balanced_accuracy=float(balanced_accuracy_score(y,p>=operating_threshold)) if operating_threshold is not None else None,operating_benign_recall=float(np.mean(p[y==0]<operating_threshold)) if operating_threshold is not None else None,operating_attack_recall=float(np.mean(p[y==1]>=operating_threshold)) if operating_threshold is not None else None,precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1),auroc=a,aupr_ap=ap,ece=float(ece),mce=float(mce),entropy_mean=float(entropy.mean()),entropy_sd=float(entropy.std()),risk_auroc=ra,risk_aupr_ap=rap,risk_fpr95=rf,nll=float(log_loss(y,np.c_[1-q,q],labels=[0,1])))

def validation_threshold(y,p):
    # Supplementary operational threshold only. Primary metrics retain 0.5 and the stated tie rule.
    f,t,th=roc_curve(y,p,drop_intermediate=False);ok=np.isfinite(th)&(th>=0)&(th<=1)
    vals=.5*(1+t[ok]-f[ok]);thresholds=th[ok];assert len(vals)
    top=np.flatnonzero(np.isclose(vals,vals.max(),atol=1e-12,rtol=0));return float(thresholds[top[np.argmin(np.abs(thresholds[top]-.5))]])

BAYES={'low_rank':'SGH_GraphBNN','dense':'Cached_dense_SGHMC'}

def family_results(df,p,threshold,model,out,rank_score=None):
    rows=[];f=df._family.to_numpy();y=df._y.to_numpy();pred=((p>.5) if rank_score is None else (rank_score>0)).astype(int);oper=p>=threshold
    for fam in sorted(set(f)):
        ix=f==fam;rows.append(dict(model=model,family=fam,support=int(ix.sum()),correct_rate=float((pred[ix]==y[ix]).mean()),attack_recall=float(pred[ix].mean()) if np.all(y[ix]==1) else None,operating_correct_rate=float((oper[ix]==y[ix]).mean())))
    csv(out/f'{model}_family_performance.csv',pd.DataFrame(rows))

def plot_results(out,models,ds,protocol):
    names={'GraphSAGE':'GraphSAGE','Temperature_GraphSAGE':'Temperature-scaled GraphSAGE','MC_Dropout_full':'MC Dropout','SGH_GraphBNN':'SGH-GraphBNN','Cached_dense_SGHMC':'Dense SGHMC','Cached_deterministic':'Cached MAP','Cached_MC_Dropout':'Cached MC Dropout','RandomForest':'Random Forest','MLP':'MLP'}
    fig,ax=plt.subplots(1,2,figsize=(11,4.5));ax[0].plot([0,1],[0,1],'k--',lw=1)
    for model in models:
        b=pd.read_csv(out/f'{model}_test_reliability.csv').dropna();r=pd.read_csv(out/f'{model}_test_attack_roc.csv')
        ax[0].plot(b.mean_probability,b.attack_frequency,marker='.',lw=1,label=names[model]);ax[1].plot(r.fpr,r.tpr,lw=1,label=names[model])
    ax[0].legend(fontsize=7);ax[0].set(xlabel='Mean attack probability',ylabel='Observed attack fraction',xlim=(0,1),ylim=(0,1));ax[1].set(xlabel='False positive rate',ylabel='True positive rate',xlim=(0,1),ylim=(0,1));ax[1].legend(fontsize=7,loc='lower right');fig.tight_layout();fig.savefig(out/'classification_and_calibration.png',dpi=300,bbox_inches='tight');plt.close(fig)

def profile_heads(heads,draws,embed,pz,n,out):
    # Retain all posterior draws for actual inference; matched sample budget is a separate fair comparison.
    rows=[];matched=min(a.shape[0]*a.shape[1] for a in draws.values())
    for name,head in heads.items():
        arr=draws[name];flat=arr.reshape(-1,arr.shape[-1]);idx=np.linspace(0,len(flat)-1,matched,dtype=int);matched_arr=flat[idx][None,:,:]
        for mode in ('all_draws','matched_draw_count'):
            if mode=='matched_draw_count' and all(a.shape[0]*a.shape[1]==matched for a in draws.values()):continue
            use=arr if mode=='all_draws' else matched_arr
            for kind in ('cached_head','end_to_end'):
                def fn():return posterior_prob(head,pz if kind=='cached_head' else embed(),use)
                fn();obs=[]
                for i in range(CFG['profile_repeats']):
                    _,r=profile(fn);obs.append(r);rows.append(dict(stage=kind,model=BAYES[name],sample_budget=mode,posterior_draws=use.shape[0]*use.shape[1],repeat=i+1,n=n,gpu=ENV['gpu'],throughput=n/max(r['seconds'],1e-12),**r))
                rows.append(dict(stage=kind+'_median',model=BAYES[name],sample_budget=mode,posterior_draws=use.shape[0]*use.shape[1],n=n,gpu=ENV['gpu'],seconds=float(np.median([r['seconds'] for r in obs])),cpu_rss_peak_mb=max(r['cpu_rss_peak_mb'] for r in obs),gpu_peak_mb=max(r['gpu_peak_mb'] for r in obs)))
    csv(out/'bayesian_resource_profile.csv',pd.DataFrame(rows))

def temperature(vl,vy):
    l=vl.cpu().numpy().astype(np.float64); y=vy.cpu().numpy(); delta=l[:,1]-l[:,0]
    def nll(logt):
        d=delta/np.exp(logt);return np.mean(np.logaddexp(0,d)-y*d)
    opt=minimize_scalar(nll,bounds=(-4,4),method='bounded'); assert opt.success
    t=float(np.exp(opt.x));return (t if nll(opt.x)<=nll(0) else 1.),dict(validation_nll_before=float(nll(0)),validation_nll_after=float(min(nll(opt.x),nll(0))),search_logT=[-4,4])

def model_count(m):return sum(p.numel() for p in m.parameters())
def pack_graph(g):
    return dict(x=g.x.cpu().numpy(),edges=g.edges,units=g.units.cpu().numpy(),tables=[t.cpu().numpy() for t in g.tables])

def unpack_graph(p):
    g=Graph.__new__(Graph);g.x=tensor(p['x']);g.edges=p['edges'];g.units=torch.as_tensor(p['units'],device=DEVICE);g.tables=[torch.as_tensor(t,device=DEVICE) for t in p['tables']];return g

def prepare_route(df,features,ds,protocol,out,measure):
    identity=digest(dict(run=RUN_HASH,route=str(out),ids=ids_hash(df._id)));path=out/'graph_preparation.joblib'
    if path.exists():
        c=joblib.load(path);assert c['identity']==identity
        splits=c['splits'];transform=c['transform'];x=c['x'];graph={k:unpack_graph(v) for k,v in c['graph'].items()};gb=GraphBuilder.__new__(GraphBuilder);gb.__dict__.update(c['builder']);gb.train=graph['train']
        if ds=='CIC':gb.knn=BlockKNN(x['train'])
        print(ds,protocol,'preprocessing and graph restored',flush=True)
        return splits,transform,x,graph,gb,c['near_report']
    splits,held,discarded,groups=partition(df,features,ds,protocol);tr=splits['train'];transform=measure('fit_train_transform',lambda:Transform().fit(df,features,tr,ds));atomic(out/'transform.joblib',lambda p:joblib.dump(transform,p))
    x={k:transform.apply(df.iloc[v]) for k,v in splits.items()}
    # Training-derived duplicate audit; no outcome-based exclusions. Retain natural class proportions subject to exclusion.
    near=BlockKNN(x['train']);dist,train_nb=measure('train_neighbor_audit',lambda:near.kneighbors(x['train'],CFG['k'] if ds=='CIC' else 1,exclude_self=True));td=dist[:,0];positive=td[td>1e-8];threshold=max(1e-8,float(np.quantile(positive,.01)) if len(positive) else 1e-8);near_report={};query_nb={}
    for k in ('validation','test'):
        ids=splits[k];dist,nb=measure(k+'_neighbor_audit',lambda k=k:near.kneighbors(x[k],CFG['k'] if ds=='CIC' else 1));d=dist[:,0];keep=d>threshold
        # Also separate test from validation after validation exclusions, using the same training-derived threshold.
        dv=np.full(len(d),np.inf)
        if k=='test':
            vref=BlockKNN(x['validation']);dv=vref.kneighbors(x[k],1)[0][:,0];keep &= dv>threshold;del vref
        near_report[k]=dict(n_before=len(d),n_after=int(keep.sum()),threshold=threshold,exact_or_near_train=int((d<=threshold).sum()),near_validation=int((dv<=threshold).sum()),excluded=int((~keep).sum()),class_support_before=df.iloc[ids]._y.value_counts().to_dict(),class_support_after=df.iloc[ids[keep]]._y.value_counts().to_dict(),source_file_overlap=len(set(df.iloc[tr]._file)&set(df.iloc[ids]._file)))
        csv(out/f'{k}_nearest_distance.csv',pd.DataFrame(dict(row_id=df.iloc[ids]._id.to_numpy(),distance_to_train=d,distance_to_validation=np.where(np.isfinite(dv),dv,np.nan),retained=keep)))
        splits[k]=ids[keep];x[k]=x[k][keep];query_nb[k]=nb[keep] if ds=='CIC' else None;assert both(df,splits[k]),f'{ds} {protocol}: duplicate control removed a class from {k}'
    del near;gc.collect()
    if ds=='CIC' and protocol=='holdout':assert (df.iloc[splits['test']]._family==held).any(),'No held family after duplicate controls'
    sub={k:df.iloc[v].reset_index(drop=True) for k,v in splits.items()}
    for k,frame in sub.items():
        a=frame[[c for c in ['_id','_file','_family','_raw_label','_y','_src','_dst','_time'] if c in frame]].copy();a['exact_feature_signature']=signatures(frame,features).astype(str);csv(out/f'{k}_split.csv',a)
    discarded=np.setdiff1d(np.arange(len(df)),np.concatenate(list(splits.values())));csv(out/'excluded_split.csv',df.iloc[discarded][['_id','_family','_y']])
    gb=measure('train_graph',lambda:GraphBuilder(ds,sub['train'],x['train'],42,train_nb if ds=='CIC' else None));graph={'train':gb.train}
    for k in ('validation','test'):
        graph[k]=measure(f'{k}_graph',lambda k=k:gb.query(sub[k],x[k],query_nb[k]));assert torch.equal(graph[k].x[:len(gb.train.x)],gb.train.x)
        for a,b in zip(gb.train.tables,graph[k].tables):assert torch.equal(a,b[:len(a)])
    if {k: ids_hash(frame._id) for k, frame in sub.items()} != SPLIT_ID_SHA256[(ds,protocol)]:
        raise ValueError(f'{ds}/{protocol}: retained split identifiers differ from the study')
    graph_info={k:dict(nodes=len(g.x),edges=len(g.edges),decision_units=len(g.units),row_ids_hash=ids_hash(sub[k]._id),families=sub[k]._family.value_counts().to_dict(),binary=sub[k]._y.value_counts().to_dict()) for k,g in graph.items()}
    overlap={}
    if ds=='NF':
        a=set(sub['train']._src)|set(sub['train']._dst)
        for k in ('validation','test'):overlap[k]=len(a&(set(sub[k]._src)|set(sub[k]._dst)))
    js(out/'split_graph_manifest.json',dict(protocol=protocol,held=held,excluded=len(discarded),split_seed=42,run_seed=CFG['seed'],features=transform.cols,scaler_mean=transform.scaler.mean_.tolist(),scaler_scale=transform.scaler.scale_.tolist(),graph=graph_info,near_duplicates=near_report,endpoint_overlap=overlap,graph_method='directed incoming training flows; zero cold-start endpoints' if ds=='NF' else 'exhaustive blocked Euclidean search in FP64; nearest-neighbor fanout; train-to-query only',fanout=CFG['fanout'],k=CFG['k'] if ds=='CIC' else None,fit_scope='training only',duplicate_policy='exact feature group disjoint; remove evaluation neighbors within training positive-distance p01; CIC source-file disjoint'))
    builder={k:v for k,v in gb.__dict__.items() if k not in ('train','knn')}
    atomic(path,lambda p:joblib.dump(dict(identity=identity,splits=splits,transform=transform,x=x,graph={k:pack_graph(g) for k,g in graph.items()},builder=builder,near_report=near_report),p,compress=1))
    return splits,transform,x,graph,gb,near_report

def route_identity(out,component,extra=None):
    return digest(dict(run=RUN_HASH,route=str(out.relative_to(RUN_DIR)),component=component,extra=extra))

def completed_fit(out,name,identity,files,fn):
    mark=out/f'{name}_fit_complete.json'
    if mark.exists():
        c=checked_json(mark);assert c['identity']==identity and all(file_sha(out/k)==v for k,v in c['files'].items())
        return False
    fn();js(mark,dict(identity=identity,files={k:file_sha(out/k) for k in files}));return True

def run_route(df,features,ds,protocol,out):
    out.mkdir(parents=True,exist_ok=True);seed=CFG['seed'];seed_all(seed);marker=out/'COMPLETE.json'
    models=ORIGINAL+(EXTRA if protocol=='primary' and seed==42 else [])
    if marker.exists():
        c=checked_json(marker);assert c['run_hash']==RUN_HASH and c['seed']==seed and c['models']==models
        for k,v in c['files'].items():assert file_sha(out/k)==v,(out/k,'completed artifact changed')
        print(ds,protocol,seed,'restored completed route',flush=True);return pd.read_csv(out/'metrics.csv',float_precision='round_trip'),c['gate']
    progress=out/'resource_events.json';prof=checked_json(progress) if progress.exists() else []
    def measure(name,fn,**extra):
        result,p=profile(fn);prof.append(dict(stage=name,**extra,**p));js(progress,prof);return result
    # Graph/transform are identical across training seeds. Fit once per dataset/protocol.
    shared=out.parent/'shared';shared.mkdir(exist_ok=True);gp=shared/'resource_events.json';gprof=checked_json(gp) if gp.exists() else []
    def gmeasure(name,fn):
        result,p=profile(fn);gprof.append(dict(stage=name,**p));js(gp,gprof);return result
    shared_mark=shared/'graph_complete.json'
    if shared_mark.exists():
        sm=checked_json(shared_mark);assert sm['run_hash']==RUN_HASH
        for f,h in sm['files'].items():assert file_sha(shared/f)==h,(f,'shared graph or split evidence changed')
    splits,transform,x,graph,gb,_=prepare_route(df,features,ds,protocol,shared,gmeasure)
    csv(shared/'resource_profile.csv',pd.DataFrame(gprof));sp=shared/'split_graph_manifest.json';assert sp.exists()
    if not shared_mark.exists():
        files={f.name:file_sha(f) for f in shared.iterdir() if f.is_file() and f.name in ('graph_preparation.joblib','transform.joblib','split_graph_manifest.json','train_split.csv','validation_split.csv','test_split.csv','excluded_split.csv','validation_nearest_distance.csv','test_nearest_distance.csv')}
        js(shared_mark,dict(run_hash=RUN_HASH,files=files))
    sub={k:df.iloc[v].reset_index(drop=True) for k,v in splits.items()};raw_y={k:s._y.to_numpy(dtype=int) for k,s in sub.items()};ys={k:yt(y) for k,y in raw_y.items()};train=sub['train'];val=sub['validation'];test=sub['test'];xx={k:tensor(a) for k,a in x.items()}
    ident=route_identity(out,'encoder',file_sha(sp));encoder_files=['encoder_best.pt','learning_curves.csv','training_settings.json']
    completed_fit(out,'encoder',ident,encoder_files,lambda:measure('encoder_training',lambda:fit_encoder(graph['train'],xx['train'],ys['train'],graph['validation'],xx['validation'],ys['validation'],out)))
    best=loadpt(out/'encoder_best.pt');enc=Encoder(xx['train'].shape[1]).to(DEVICE);base=Head(CFG['hidden']*graph['train'].units.shape[1]+xx['train'].shape[1]).to(DEVICE);enc.load_state_dict(best['encoder']);base.load_state_dict(best['head']);enc.eval();base.eval()
    hh=hashlib.sha256()
    for name,value in enc.state_dict().items():hh.update(name.encode());hh.update(value.detach().cpu().numpy().tobytes())
    enc_hash=hh.hexdigest();zz={}
    for k in sub:
        path=out/f'{k}_cache.npz';mark=out/f'{k}_cache.json';cache_id=digest(dict(encoder=enc_hash,ids=ids_hash(sub[k]._id)))
        if mark.exists():
            c=checked_json(mark);assert c['identity']==cache_id and c['sha']==file_sha(path)
            with np.load(path,allow_pickle=False) as f:
                assert np.array_equal(f['ids'],sub[k]._id.to_numpy(dtype=str));zz[k]=tensor(f['z'])
        else:
            z=measure(f'{k}_embedding_cache',lambda k=k:cache(enc,graph[k],xx[k]));assert len(z)==len(sub[k]) and torch.isfinite(z).all()
            atomic(path,lambda p,k=k,z=z:save_npz(p,z=z.cpu().numpy(),ids=sub[k]._id.to_numpy(dtype=str)));js(mark,dict(identity=cache_id,sha=file_sha(path)));zz[k]=z
    # Identical, fixed class-proportional train subset across all seeds and cached head comparisons.
    rng=np.random.default_rng(42);nhead=min(CFG['head_n'],len(train));a0=np.flatnonzero(raw_y['train']==0);a1=np.flatnonzero(raw_y['train']==1);n0=max(1,min(len(a0),nhead-1,round(nhead*len(a0)/len(train))));n1=nhead-n0
    if n1>len(a1):n1=len(a1);n0=nhead-n1
    sel=np.sort(np.r_[rng.choice(a0,n0,replace=False),rng.choice(a1,n1,replace=False)]);hz=zz['train'][sel];hy=ys['train'][sel];headhash=ids_hash(train.iloc[sel]._id)
    hfile=shared/'head_subset.csv';hframe=train.iloc[sel][['_id','_family','_y']]
    if hfile.exists():assert ids_hash(pd.read_csv(hfile,dtype={'_id':str})._id)==headhash
    else:csv(hfile,hframe)
    assert len(sel)==nhead and len(np.unique(sel))==nhead and hy.unique().numel()==2
    # Pretrained shared hidden layer and training-only reduced basis.
    basis_path=out/'fixed_basis.pt';basis_identity=route_identity(out,'fixed_basis',dict(encoder=enc_hash,base=file_sha(out/'encoder_best.pt'),head=headhash))
    if basis_path.exists():
        c=checked_load(basis_path,basis_identity);basis=FixedBasis.restore(c['basis']);basis_seconds=c['seconds']
    else:
        t=time.perf_counter();basis=measure('fixed_basis_fit',lambda:FixedBasis(base,hz));sync();basis_seconds=time.perf_counter()-t;pt(basis_path,dict(identity=basis_identity,basis=basis.payload(),seconds=basis_seconds))
    heads={'low_rank':LinearHead(basis,True)}
    if 'Cached_dense_SGHMC' in models:heads['dense']=LinearHead(basis,False)
    draws={};reports={};sam_ids={}
    for name,head in heads.items():
        sid=route_identity(out,'SGHMC',dict(name=name,basis=file_sha(basis_path),head=headhash,dimension=head.dim));sam_ids[name]=sid
        draws[name],reports[name]=measure(name+('_SGHMC_restore' if (out/name/'COMPLETE.json').exists() else '_SGHMC_fit'),lambda name=name,head=head,sid=sid:fit_sampler(head,hz,hy,zz['validation'],ys['validation'],out,name,sid))
        if not reports[name]['sampler_gate']:raise SamplerHold(f'{ds}/{protocol}/seed{seed}/{name}: convergence or noise/reference gate failed; no test results generated for this route')
    map_beta=checked_load(out/'low_rank'/'force_reference.pt',sam_ids['low_rank'])['map'].to(DEVICE)
    retr=rf=mlp=None
    if 'Cached_MC_Dropout' in models:
        # Same training subset; nonlinear head-only dropout is a cheap alternative, not the matched MAP.
        retr=copy.deepcopy(base);rid=route_identity(out,'cached_dropout',headhash)
        completed_fit(out,'cached_dropout',rid,['cached_retrained.pt','cached_retrained_learning.csv'],lambda:measure('cached_dropout_head_training',lambda:fit_head(retr,hz,hy,out,'cached_retrained',vz=zz['validation'],vy=ys['validation'])))
        retr.load_state_dict(loadpt(out/'cached_retrained.pt'));retr.eval()
        rid=route_identity(out,'RF',ids_hash(train._id))
        def train_rf():
            rf0=measure('random_forest_training',lambda:fit_forest(x['train'],raw_y['train'],out));atomic(out/'random_forest.joblib',lambda p:joblib.dump(rf0,p,compress=1))
        completed_fit(out,'RF',rid,['random_forest.joblib'],train_rf);rf=joblib.load(out/'random_forest.joblib')
        seed_all(seed+53);mlp=Head(xx['train'].shape[1]).to(DEVICE);mid=route_identity(out,'MLP',ids_hash(train._id))
        completed_fit(out,'MLP',mid,['tabular_MLP.pt','tabular_MLP_learning.csv'],lambda:measure('MLP_training',lambda:fit_head(mlp,xx['train'],ys['train'],out,'tabular_MLP',weighted=True,vz=xx['validation'],vy=ys['validation'])))
        mlp.load_state_dict(loadpt(out/'tabular_MLP.pt'));mlp.eval()
    v_logits=logits(base,zz['validation']);temp,tinfo=temperature(v_logits,ys['validation']);js(out/'temperature.json',dict(T=temp,**tinfo));assert np.isfinite(temp) and temp>0
    encoder_count=model_count(enc);frozen_head=int(basis.weight.numel()+basis.bias.numel());counts={m:encoder_count+model_count(base) for m in ORIGINAL[:3]};counts['Temperature_GraphSAGE']+=1;counts['SGH_GraphBNN']=encoder_count+frozen_head+heads['low_rank'].dim
    if retr is not None:counts.update(Cached_deterministic=counts['SGH_GraphBNN'],Cached_dense_SGHMC=encoder_count+frozen_head+heads['dense'].dim,Cached_MC_Dropout=encoder_count+model_count(retr),RandomForest=sum(t.tree_.node_count for t in rf.estimators_),MLP=model_count(mlp))
    js(out/'model_settings.json',dict(counts=counts,rf_count_definition='tree nodes, not neural parameters',sampled_parameters={name:h.dim for name,h in heads.items()},rank=int(basis.basis.shape[1]),fixed_feature_map_parameters=frozen_head,fixed_standardization_values=int(basis.mean.numel()+basis.scale.numel()),fixed_projection_values=int(basis.basis.numel()),head_n=nhead,head_subset_hash=headhash,parameter_count_definition='encoder and hidden-map weights plus fitted/sampled coefficients; standardization/projection buffers separate',bayesian_head='conditional logistic regression on frozen standardized hidden representation; low-rank basis includes pretrained contrast',cached_deterministic='matched reduced MAP',cached_mc_dropout='nonlinear head-only dropout on identical cached training subset',RF=dict(trees=CFG['rf_trees'],max_depth=12,class_weight='balanced'),MLP='one hidden layer, inverse-frequency weighted cross entropy',sampler_target='summed unweighted unsmoothed binary logistic likelihood over fixed training subset and Gaussian coefficient prior',tuning='fixed DEVELOPMENT settings; validation balanced accuracy for neural checkpoints; positive temperature fitted on validation NLL; bounded stability and diagnostic search; validation operating threshold; no test tuning'))
    @torch.no_grad()
    def margin(z):
        l=logits(base,z).double();return (l[:,1]-l[:,0]).cpu().numpy()
    @torch.no_grad()
    def predict(model,g,features,z,check=False):
        if model=='GraphSAGE':return expit(margin(z))
        if model=='Temperature_GraphSAGE':return expit(margin(z)/temp)
        if model=='SGH_GraphBNN':return posterior_prob(heads['low_rank'],z,draws['low_rank'])
        if model=='Cached_dense_SGHMC':return posterior_prob(heads['dense'],z,draws['dense'])
        if model=='Cached_deterministic':return expit((heads['low_rank'].design(z)@map_beta).cpu().numpy())
        if model=='RandomForest':return rf.predict_proba(features.cpu().numpy())[:,list(rf.classes_).index(1)]
        if model=='MLP':return probs(logits(mlp,features))
        if model in ('MC_Dropout_full','Cached_MC_Dropout'):
            a=[]
            for j in range(CFG['mc_passes']):
                torch.manual_seed(seed+700+j)
                if model=='MC_Dropout_full':a.append(probs(logits(base,cache(enc,g,features,True),True)))
                else:a.append(probs(logits(retr,z,True)))
            if check:assert not np.array_equal(a[0],a[1]),f'{model}: stochastic passes identical'
            return np.mean(a,axis=0)
        raise ValueError(model)
    scores={};margins={};temperature_checks={};thresholds={};metrics=[]
    def predict_split(model,k):
        if model in ('GraphSAGE','Temperature_GraphSAGE'):
            if k not in margins:margins[k]=margin(zz[k])
            a=margins[k];b=a/temp;assert np.isfinite(a).all() and np.isfinite(b).all() and np.array_equal(a>0,b>0)
            assert np.all(np.diff(b[np.argsort(a,kind='stable')])>=0)
            scores[model,k]=a
            if model=='Temperature_GraphSAGE':temperature_checks[k]=dict(T=temp,class_decisions_preserved=True,rank_reversals=0,ranking='shared unsaturated margin')
            return expit(a if model=='GraphSAGE' else b)
        if model=='Cached_deterministic':
            scores[model,k]=(heads['low_rank'].design(zz[k])@map_beta).cpu().numpy();return expit(scores[model,k])
        return predict(model,graph[k],xx[k],zz[k],True)
    # Per-model evidence checkpoint, so completed predictions are not recomputed after disconnection.
    def evaluate_model(model,k):
        mpath=out/f'{model}_{k}_metric.json';predfile=out/f'{model}_{k}_predictions.csv'
        if mpath.exists():
            rec=checked_json(mpath);assert rec['identity']==route_identity(out,model+'_'+k,ids_hash(sub[k]._id))
            for f,h in rec['files'].items():assert file_sha(out/f)==h
            r=rec['metric'];assert r['dataset']==ds and r['protocol']==protocol and r['seed']==seed
            if k=='validation':thresholds[model]=r['operating_threshold']
            return r
        p=predict_split(model,k)
        if k=='validation':thresholds[model]=validation_threshold(raw_y[k],p)
        r=evaluate(raw_y[k],p,sub[k],out,model,k,rank_score=scores.get((model,k)),operating_threshold=thresholds[model]);r.update(dataset=ds,protocol=protocol,seed=seed)
        if protocol=='holdout' and k=='test':family_results(sub[k],p,thresholds[model],model,out,rank_score=scores.get((model,k)))
        files={f.name:file_sha(f) for f in out.glob(f'{model}_{k}_*.csv')}
        if protocol=='holdout' and k=='test':f=out/f'{model}_family_performance.csv';files[f.name]=file_sha(f)
        js(mpath,dict(identity=route_identity(out,model+'_'+k,ids_hash(sub[k]._id)),metric=r,files=files));return r
    for model in models:metrics.append(evaluate_model(model,'validation'))
    # No final test evaluation until convergence and operating rule are locked.
    vr=next(r for r in metrics if r['model']=='SGH_GraphBNN');collapse=bool(vr['benign_recall']==0 or vr['recall']==0);operating_ok=bool(vr['operating_benign_recall']>0 and vr['operating_attack_recall']>0)
    js(out/'validation_settings.json',dict(thresholds=thresholds,threshold_selection='maximize validation balanced accuracy; ties closest to 0.5; primary >0.5 and operating >=threshold',temperature=temp,encoder=checked_json(out/'training_settings.json'),samplers=reports,head_n=nhead,head_class_counts=train.iloc[sel]._y.value_counts().to_dict(),head_subset_hash=headhash,test_used_for_selection=False))
    if collapse or not operating_ok:raise SamplerHold(f'{ds}/{protocol}/seed{seed}: validation class-collapse gate failed; no test predictions made')
    for model in models:metrics.append(evaluate_model(model,'test'))
    for model in ('GraphSAGE','SGH_GraphBNN'):metrics.append(evaluate_model(model,'train'))
    for k in ('validation','test'):
        a=pd.read_csv(out/f'GraphSAGE_{k}_predictions.csv',float_precision='round_trip');b=pd.read_csv(out/f'Temperature_GraphSAGE_{k}_predictions.csv',float_precision='round_trip');assert np.array_equal(a.ranking_score,b.ranking_score) and np.array_equal(a.pred,b.pred)
        temperature_checks[k]=dict(T=temp,class_decisions_preserved=True,rank_reversals=0,ranking='shared unsaturated margin')
    js(out/'temperature_invariance.json',temperature_checks)
    # Fair resource comparison on common raw test rows, same hardware; selected full posterior draw counts reported.
    # Profile seed 42 only, so no duplicate performance experiments across seeds.
    if protocol=='primary' and seed==CFG['profile_seed']:
        rfile=out/'inference_resource_profile.csv';rmark=out/'inference_profile_complete.json'
        if rmark.exists():assert checked_json(rmark)['sha']==file_sha(rfile)
        else:
            raw=test.iloc[:min(CFG['profile_n'],len(test))].reset_index(drop=True);px=tensor(transform.apply(raw));pg=gb.query(raw,px.cpu().numpy());pz=cache(enc,pg,px);n=len(raw);rows=[]
            def embed():
                aa=transform.apply(raw);xt=tensor(aa);g=gb.query(raw,aa);return cache(enc,g,xt)
            def end_to_end(model):
                aa=transform.apply(raw);xt=tensor(aa)
                if model in ('RandomForest','MLP'):return predict(model,None,xt,None)
                g=gb.query(raw,aa)
                if model=='MC_Dropout_full':return predict(model,g,xt,None)
                return predict(model,g,xt,cache(enc,g,xt))
            for model in models:
                for kind in ('end_to_end','cached_head') if model not in ('RandomForest','MLP','MC_Dropout_full') else ('end_to_end',):
                    fn=(lambda model=model:end_to_end(model)) if kind=='end_to_end' else (lambda model=model:predict(model,pg,px,pz))
                    fn();obs=[]
                    for i in range(CFG['profile_repeats']):
                        _,rec=profile(fn);obs.append(rec);rows.append(dict(stage=kind,model=model,sample_budget='all_draws' if model in BAYES.values() else 'not_applicable',posterior_draws=next((int(a.shape[0]*a.shape[1]) for nm,a in draws.items() if BAYES[nm]==model),None),repeat=i+1,n=n,gpu=ENV['gpu'],throughput=n/max(rec['seconds'],1e-12),**rec))
                    rows.append(dict(stage=kind+'_median',model=model,sample_budget='all_draws' if model in BAYES.values() else 'not_applicable',posterior_draws=next((int(a.shape[0]*a.shape[1]) for nm,a in draws.items() if BAYES[nm]==model),None),n=n,gpu=ENV['gpu'],seconds=float(np.median([r['seconds'] for r in obs])),cpu_rss_peak_mb=max(r['cpu_rss_peak_mb'] for r in obs),gpu_peak_mb=max(r['gpu_peak_mb'] for r in obs)))
            # Separate matched-draw comparison, regardless of whether chain lengths differ.
            matched=min(a.shape[0]*a.shape[1] for a in draws.values())
            for name,head in heads.items():
                flat=draws[name].reshape(-1,head.dim);use=flat[np.linspace(0,len(flat)-1,matched,dtype=int)][None,:,:]
                for kind in ('cached_head','end_to_end'):
                    def fn():return posterior_prob(head,pz if kind=='cached_head' else embed(),use)
                    fn();obs=[]
                    for i in range(CFG['profile_repeats']):
                        _,rec=profile(fn);obs.append(rec);rows.append(dict(stage=kind,model=BAYES[name],sample_budget='matched_draw_count',posterior_draws=matched,repeat=i+1,n=n,gpu=ENV['gpu'],throughput=n/max(rec['seconds'],1e-12),**rec))
                    rows.append(dict(stage=kind+'_median',model=BAYES[name],sample_budget='matched_draw_count',posterior_draws=matched,n=n,gpu=ENV['gpu'],seconds=float(np.median([r['seconds'] for r in obs])),cpu_rss_peak_mb=max(r['cpu_rss_peak_mb'] for r in obs),gpu_peak_mb=max(r['gpu_peak_mb'] for r in obs)))
            csv(rfile,pd.DataFrame(rows));js(rmark,dict(sha=file_sha(rfile),n=n,ids_hash=ids_hash(raw._id),warmup=1,repeats=CFG['profile_repeats'],scope='raw feature transform + query graph + encoder + prediction; cached comparison excludes graph/encoder; common GPU/session; no edge device measurements'))
    js(out/'resource_events.json',prof);csv(out/'resource_profile.csv',pd.DataFrame(prof))
    js(out/'storage_and_training.json',dict(cache_bytes=sum((out/f'{k}_cache.npz').stat().st_size for k in sub),encoder_training_seconds=checked_json(out/'training_settings.json')['training_seconds'],cached_dropout_training_seconds=checked_json(out/'cached_retrained_training.json')['seconds'] if retr is not None else None,mlp_training_seconds=checked_json(out/'tabular_MLP_training.json')['seconds'] if mlp is not None else None,random_forest_training_seconds=joblib.load(out/'random_forest_progress.joblib')['elapsed'] if rf is not None else None,basis_seconds=basis_seconds,fixed_basis_bytes=basis_path.stat().st_size,posterior_bytes={name:(out/f'{name}_draws.npz').stat().st_size for name in heads},sampler_selected_seconds={name:r['sampling_seconds'] for name,r in reports.items()},sampler_geometry_seconds={name:r['reference_seconds'] for name,r in reports.items()},internal_reference_seconds={name:r.get('internal_reference_seconds',0.) for name,r in reports.items()},profiling_note='shared graph setup logged separately; route events include attempted and resumed computation, selected-chain seconds distinct from tuning; desktop/server GPU profiling'))
    m=pd.DataFrame(metrics);assert len(m)==2*len(models)+2 and not m.duplicated(['model','split']).any();csv(out/'metrics.csv',m)
    if seed==42:plot_results(out,models,ds,protocol);posterior_figures(out,heads);evaluation_figures(out,models)
    gate=dict(execution='PASS',scientific_gate='PASS',samplers={name:bool(r['sampler_gate']) for name,r in reports.items()},primary_threshold_collapse=collapse,validation_operating_both_classes=operating_ok,seed=seed)
    js(out/'route_gate.json',gate)
    files={f.name:file_sha(f) for f in out.iterdir() if f.is_file() and (f.suffix in ('.json','.csv','.png') or f.name.endswith('_draws.npz') or f.name.endswith('_diagnostic_probes.npz')) and f.name!='COMPLETE.json' and 'progress' not in f.name}
    js(marker,dict(run_hash=RUN_HASH,seed=seed,models=models,gate=gate,shared_manifest_sha=file_sha(sp),head_subset_hash=headhash,files=files));print(ds,protocol,seed,'complete',flush=True);return m,gate


def posterior_figures(out,heads):
    # Real trace/KDE from retained draws only; never fit a Gaussian and label it empirical.
    from scipy.stats import gaussian_kde
    for name in heads:
        with np.load(out/f'{name}_diagnostic_probes.npz',allow_pickle=False) as f:a=f['draws'];ll=f['log_likelihood_probe'];pp=f['probability_probe']
        series=[('Coefficient 0',a[:,:,0]),('Validation probability 0',pp[:,:,0]),('Validation log likelihood',ll)]
        fig,axes=plt.subplots(3,2,figsize=(10,8))
        for i,(label,series_a) in enumerate(series):
            for c,row in enumerate(series_a):
                axes[i,0].plot(np.arange(1,len(row)+1),row,lw=.5,label=f'Chain {c+1}');lo,hi=np.quantile(row,[.001,.999]);grid=np.linspace(lo,hi,200)
                if np.std(row)>0:axes[i,1].plot(grid,gaussian_kde(row)(grid),label=f'Chain {c+1}')
            axes[i,0].set(ylabel=label,xlabel='Retained draw index');axes[i,1].set(xlabel=label,ylabel='Empirical KDE');axes[i,0].legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/f'{name}_trace_and_density.png',dpi=300,bbox_inches='tight');plt.close(fig)


def evaluation_figures(out,models):
    names={'GraphSAGE':'GraphSAGE','Temperature_GraphSAGE':'Temperature-scaled','MC_Dropout_full':'MC Dropout','SGH_GraphBNN':'SGH-GraphBNN','Cached_dense_SGHMC':'Dense SGHMC','Cached_deterministic':'Cached MAP','Cached_MC_Dropout':'Cached MC Dropout','RandomForest':'Random Forest','MLP':'MLP'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for model in models:
        f=out/f'{model}_test_attack_pr.csv';a=pd.read_csv(f);axes[0].plot(a.recall,a.precision,label=names[model],lw=1)
        f=out/f'{model}_test_error_roc.csv'
        if f.exists():a=pd.read_csv(f);axes[1].plot(a.fpr,a.tpr,label=names[model],lw=1)
    axes[0].set(xlabel='Attack recall',ylabel='Attack precision',xlim=(0,1),ylim=(0,1));axes[1].plot([0,1],[0,1],'k--',lw=.8);axes[1].set(xlabel='False positive rate',ylabel='Misclassification detection TPR',xlim=(0,1),ylim=(0,1));axes[0].legend(fontsize=7);axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'precision_recall_and_error_detection.png',dpi=300,bbox_inches='tight');plt.close(fig)
    a=pd.read_csv(out/'learning_curves.csv');fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(a.epoch,a.train_accuracy,label='Training accuracy');axes[0].plot(a.epoch,a.validation_accuracy,label='Validation accuracy');axes[0].plot(a.epoch,a.validation_balanced_accuracy,label='Validation balanced accuracy');axes[0].legend(fontsize=8);axes[0].set(xlabel='Epoch',ylabel='Accuracy');axes[1].plot(a.epoch,a.train_loss,label='Weighted training loss');axes[1].plot(a.epoch,a.validation_nll,label='Unweighted validation NLL');axes[1].set(xlabel='Epoch',ylabel='Loss');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=300,bbox_inches='tight');plt.close(fig)
    f=pd.read_csv(out/'SGH_GraphBNN_test_predictions.csv');cm=confusion_matrix(f.y,f.pred,labels=[0,1]);fig,ax=plt.subplots(figsize=(4.5,4));ax.imshow(cm/cm.sum(axis=1,keepdims=True),vmin=0,vmax=1,cmap='Blues')
    for i in range(2):
        for j in range(2):
            rate=cm[i,j]/cm[i].sum();ax.text(j,i,f'{cm[i,j]:,}\n{rate:.3f}',ha='center',va='center',color='white' if rate>.5 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Benign','Attack'],yticklabels=['Benign','Attack'],xlabel='Predicted class',ylabel='Actual class');fig.tight_layout();fig.savefig(out/'SGH_GraphBNN_confusion.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Exact reference checks on the logistic posterior and whitened gradient.
def toy_checks():
    dev=DEVICE;gen=generator(123,dev);x=torch.randn((128,3),device=dev,dtype=torch.float64,generator=gen);x[:,-1]=1.;beta=torch.tensor([.7,-.4,.1],device=dev,dtype=torch.float64);y=(torch.rand(128,device=dev,generator=gen)<torch.sigmoid(x@beta)).double();f=LogisticForce(x,y).setup();q=torch.tensor([.2,-.3,.5],device=dev,dtype=torch.float64);q.requires_grad_(True);b=f.beta(q);loss=(F.softplus(x@b)-y*(x@b)).sum()+b.square().sum()/2;ag=torch.autograd.grad(loss,q)[0];assert torch.allclose(f.full(q.detach()),ag,atol=1e-8,rtol=1e-8)
    # Taylor control variate identity, unbiased stratified estimate and covariance check.
    assert torch.allclose(f.cv(q.detach())+f.residual(q.detach()).sum(0),ag,atol=1e-8,rtol=1e-8)
    plan=f.plan_report(40);assert plan['certainty']+sum(a['sample'] for a in plan['strata'])==40
    rr=generator(991,dev);samples=[];covs=[]
    for j in range(600):
        sg,cv=f.stochastic(q.detach(),40,rr);samples.append(sg.cpu().numpy());covs.append(cv.cpu().numpy())
    samples=np.asarray(samples);expected=f.audit(q.detach(),40).cpu().numpy();emp=np.cov(samples,rowvar=False);estimated=np.mean(covs,axis=0)
    assert np.linalg.norm(samples.mean(0)-ag.cpu().numpy())<6*np.sqrt(np.trace(expected)/len(samples))+1e-8
    assert np.linalg.norm(emp-expected)<.35*np.linalg.norm(expected)+1e-9
    assert np.linalg.norm(estimated-expected)<.35*np.linalg.norm(expected)+1e-9
    # Exact integrated reference for a one-dimensional logistic model.
    a=torch.ones((20,1),device=dev,dtype=torch.float64);yy=torch.cat([torch.ones(12,device=dev),torch.zeros(8,device=dev)]).double();g=LogisticForce(a,yy).setup();grid=np.linspace(-10,10,40001);lw=12*grid-20*np.logaddexp(0,grid)-grid**2/2;w=np.exp(lw-lw.max());w/=w.sum();mean=float(w@grid);sd=float(np.sqrt(w@((grid-mean)**2)))
    rng=generator(100,dev);qq=torch.zeros(1,device=dev,dtype=torch.float64);v=qq.clone();draw=[]
    for j in range(6500):
        qq,v,_,_,_=sgh_step(g,qq,v,.15,.8,20,rng,full=True)
        if j>=500:draw.append(float(g.beta(qq)))
    err=abs(np.mean(draw)-mean);sd_err=abs(np.std(draw)-sd);assert err<.10 and sd_err<.10,(err,sd_err)
    # Exact interruption continuation with the same local generator.
    rng=generator(17,dev);q=torch.zeros(3,device=dev,dtype=torch.float64);v=q.clone()
    for j in range(8):q,v,*_=sgh_step(f,q,v,.08,.8,100,rng)
    sq,sv,rs=q.clone(),v.clone(),rng.get_state().clone()
    for j in range(8):q,v,*_=sgh_step(f,q,v,.08,.8,100,rng)
    rng.set_state(rs)
    for j in range(8):sq,sv,*_=sgh_step(f,sq,sv,.08,.8,100,rng)
    assert torch.equal(q,sq) and torch.equal(v,sv)
    return dict(gradient='PASS',whitening='PASS',quadrature_reference_mean=mean,quadrature_reference_sd=sd,sampled_mean=float(np.mean(draw)),sampled_sd=float(np.std(draw)),checkpoint_continuation='PASS',stratified_force_and_covariance='PASS',reference_test='full-batch diagnostic only')

from scipy.stats import t

def paired_statistics(p, out):
    p, out = Path(p), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source_sha = file_sha(p)
    T=pd.read_csv(p,float_precision='round_trip'); seeds=[42,123,2024,3407,777]
    models=['GraphSAGE','Temperature_GraphSAGE','MC_Dropout_full']; proposed='SGH_GraphBNN'
    metrics={'ece':-1,'nll':-1,'risk_auroc':1,'risk_fpr95':-1,'auroc':1,'balanced_accuracy':1,'f1':1,'accuracy':1,'operating_balanced_accuracy':1}
    rows=[];pairs=[]
    for ds in ['NF','CIC']:
     g=T[(T.dataset==ds)&(T.protocol=='primary')&(T.split=='test')&T.model.isin(models+[proposed])]
     assert len(g)==20 and not g.duplicated(['seed','model']).any()
     assert g.groupby('seed').n.nunique().eq(1).all() and g.n.nunique()==1
     for metric,direction in metrics.items():
      for b in models:
       a=g[g.model==proposed].set_index('seed').loc[seeds,metric].to_numpy();c=g[g.model==b].set_index('seed').loc[seeds,metric].to_numpy()
       assert np.isfinite(a).all() and np.isfinite(c).all()
       d=direction*(a-c);mean=d.mean();sd=d.std(ddof=1);half=t.ppf(.975,4)*sd/np.sqrt(5);lo=mean-half;hi=mean+half
       ties=np.isclose(d,0,rtol=0,atol=1e-12);wins=int(((d>0)&~ties).sum());losses=int(((d<0)&~ties).sum())
       row=dict(dataset=ds,baseline=b,metric=metric,scope='priority' if metric not in ('accuracy','operating_balanced_accuracy') else 'supplemental',n_pairs=5,sg_mean=a.mean(),baseline_mean=c.mean(),mean_favorable_difference=mean,sd_difference=sd,ci_lower=lo,ci_upper=hi,relative_favorable_change_pct=100*mean/c.mean() if c.mean()!=0 else np.nan,wins=wins,ties=int(ties.sum()),losses=losses,interval='favorable' if lo>0 else 'unfavorable' if hi<0 else 'includes_zero')
       rows.append(row)
       for seed,av,cv,dv in zip(seeds,a,c,d):pairs.append(dict(dataset=ds,baseline=b,metric=metric,seed=seed,sg_value=av,baseline_value=cv,favorable_difference=dv))
    R=pd.DataFrame(rows);P=pd.DataFrame(pairs);R.to_csv(out/'paired_effects.csv',index=False,float_format='%.17g');P.to_csv(out/'paired_seed_differences.csv',index=False,float_format='%.17g')
    C=R[R.scope=='priority']; core=C[C.metric.isin(['ece','nll','risk_auroc','risk_fpr95'])]
    summary=dict(source_sha256=source_sha,source_rows=len(T),primary_rows=40,priority_comparisons=len(C),priority_intervals=C.interval.value_counts().to_dict(),core_comparisons=len(core),core_intervals=core.interval.value_counts().to_dict(),core_all_five_wins=int((core.wins==5).sum()),supplemental_comparisons=len(R)-len(C),t_critical=float(t.ppf(.975,4)),tie_tolerance=1e-12)
    (out/'statistical_summary.json').write_text(json.dumps(summary,indent=2))
    return R, P, summary


def close(a,b,key):
    if a is None or pd.isna(a):assert b is None or pd.isna(b),key
    else:assert b is not None and np.isclose(float(a),float(b),rtol=2e-10,atol=2e-12),(key,a,b)

def audit_predictions(out,r,frame):
    model=r.model;k=r.split;pfile=out/f'{model}_{k}_predictions.csv';df=pd.read_csv(pfile,dtype={'row_id':str},float_precision='round_trip')
    assert len(df)==int(r.n)==len(frame) and df.row_id.is_unique and df.row_id.tolist()==frame._id.tolist()
    y=df.y.to_numpy(dtype=int);p=df.p_attack.to_numpy();s=df.ranking_score.to_numpy();a=df.pred.to_numpy(dtype=int);e=(a!=y).astype(int)
    assert np.array_equal(y,frame._y.to_numpy()) and df.family.tolist()==frame._family.tolist() and df.original_label.astype(str).tolist()==frame._raw_label.astype(str).tolist()
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.isfinite(s).all();assert np.array_equal(a,(s>0).astype(int) if df.ranking_score_type.iloc[0]=='logit_margin' else (p>.5).astype(int));assert np.array_equal(e,df.error)
    tn,fp,fn,tp=confusion_matrix(y,a,labels=[0,1]).ravel();assert [tn,fp,fn,tp]==[r.tn,r.fp,r.fn,r.tp]
    checks=dict(accuracy=accuracy_score(y,a),balanced_accuracy=balanced_accuracy_score(y,a),benign_recall=tn/(tn+fp),mcc=matthews_corrcoef(y,a),precision=precision_score(y,a,zero_division=0),recall=recall_score(y,a,zero_division=0),f1=f1_score(y,a,zero_division=0),auroc=roc_auc_score(y,s),aupr_ap=average_precision_score(y,s))
    q=np.clip(p,1e-12,1-1e-12);entropy=-q*np.log(q)-(1-q)*np.log1p(-q);assert np.allclose(entropy,df.entropy,rtol=1e-12,atol=1e-12)
    checks.update(nll=log_loss(y,np.c_[1-q,q],labels=[0,1]),entropy_mean=entropy.mean(),entropy_sd=entropy.std())
    bins=np.minimum((p*10).astype(int),9);bt=pd.read_csv(out/f'{model}_{k}_reliability.csv',float_precision='round_trip');gaps=[];weights=[]
    for j in range(10):
        ix=bins==j;n=int(ix.sum());assert n==int(bt.iloc[j]['count']);assert int(bt.iloc[j].bin)==j
        if n:
            mp=p[ix].mean();fr=y[ix].mean();gap=abs(mp-fr);close(mp,bt.iloc[j].mean_probability,'bin probability');close(fr,bt.iloc[j].attack_frequency,'bin frequency');close(gap,bt.iloc[j].gap,'bin gap');gaps.append(gap);weights.append(n)
    checks['ece']=np.average(gaps,weights=weights);checks['mce']=max(gaps);assert sum(weights)==len(y)
    for tag,targ,score in [('attack',y,s),('error',e,entropy)]:
        if len(np.unique(targ))<2:
            if tag=='error':checks.update(risk_auroc=None,risk_aupr_ap=None,risk_fpr95=None)
            continue
        f,t,th=roc_curve(targ,score,drop_intermediate=False);pr,re,thr=precision_recall_curve(targ,score);roc=pd.read_csv(out/f'{model}_{k}_{tag}_roc.csv',float_precision='round_trip');prc=pd.read_csv(out/f'{model}_{k}_{tag}_pr.csv',float_precision='round_trip');assert np.allclose(roc.fpr,f) and np.allclose(roc.tpr,t) and np.allclose(prc.precision,pr) and np.allclose(prc.recall,re)
        if tag=='error':
            i=np.searchsorted(t,.95,side='left');f95=f[i] if t[i]==.95 or i==0 else f[i-1]+(.95-t[i-1])/(t[i]-t[i-1])*(f[i]-f[i-1]);checks.update(risk_auroc=roc_auc_score(e,entropy),risk_aupr_ap=average_precision_score(e,entropy),risk_fpr95=f95);assert checks['risk_auroc']<=1-.05*f95+1e-10
    oper=(p>=r.operating_threshold).astype(int);assert np.array_equal(oper,df.operating_pred);checks.update(operating_balanced_accuracy=balanced_accuracy_score(y,oper),operating_benign_recall=np.mean(oper[y==0]==0),operating_attack_recall=np.mean(oper[y==1]==1))
    for key,val in checks.items():close(val,r[key],f'{model}/{k}/{key}')
    return dict(model=model,split=k,n=len(y),metrics_checked=len(checks)+4,raw_sha=file_sha(pfile),status='PASS')



def main(data_dir='data', output_dir='results', nf_archive=None, cic_archive=None,
         check_inputs=False, self_test=False, source_hash=None):
    global ARCHIVES, RESULTS_ROOT, RUN_HASH, RUN_DIR, ENV
    if self_test:
        print(json.dumps(toy_checks(), indent=2))
        return
    data_dir = Path(data_dir).expanduser().resolve()
    RESULTS_ROOT = Path(output_dir).expanduser().resolve()
    ARCHIVES = {'NF': Path(nf_archive).expanduser().resolve() if nf_archive else data_dir/'NF-ToN-IoT-v3.zip',
                'CIC': Path(cic_archive).expanduser().resolve() if cic_archive else data_dir/'CICIoT2023.zip'}
    for ds, path in ARCHIVES.items():
        if not path.is_file():
            raise FileNotFoundError(f'{ds} source archive not found: {path}')
    fingerprints = {ds: archive_fingerprint(path, ds) for ds, path in ARCHIVES.items()}
    if check_inputs:
        print('Both source archives match the required CSV member names, CRCs and sizes.')
        return
    if DEVICE.type != 'cuda':
        raise RuntimeError('A CUDA-enabled GPU is required for the complete experiment.')
    versions = dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                    pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,
                    arviz=az.__version__,matplotlib=matplotlib.__version__,joblib=joblib.__version__,
                    cuda=torch.version.cuda)
    ENV = dict(**versions,gpu=torch.cuda.get_device_name(),
               gpu_vram_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
               ram_gib=psutil.virtual_memory().total/2**30,device=str(DEVICE),
               precision='FP32 graph encoder, FP64 Bayesian geometry and sampling')
    CFG['seed'] = 42
    _EXCLUSION_CACHE.clear()
    if source_hash is None:
        source_hash = file_sha(Path(__file__))
    RUN_HASH = digest(dict(source=source_hash,config=CFG,archives=fingerprints,versions=versions,gpu=ENV['gpu']))
    RUN_DIR = RESULTS_ROOT / RUN_HASH[:16]
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    run_manifest = dict(run_hash=RUN_HASH,config=copy.deepcopy(CFG),environment=ENV,
                        archive_fingerprints=fingerprints,implementation_sha256=source_hash,
                        method='conditional fixed-basis SGHMC over frozen graph embeddings')
    if (RUN_DIR/'run_manifest.json').exists():
        assert checked_json(RUN_DIR/'run_manifest.json')['run_hash'] == RUN_HASH
    else:
        js(RUN_DIR/'run_manifest.json',run_manifest)
    checkpath = RUN_DIR/'sampler_unit_checks.json'
    if not checkpath.exists():
        js(checkpath,toy_checks())
    print('Results directory:',RUN_DIR,flush=True)
    PLAN=[(ds,p,s) for ds in ('NF','CIC') for p in ('primary','holdout') for s in (SEEDS if p=='primary' else [42])]
    assert len(PLAN)==12
    all_metrics=[];route_status=[];blocked=False;cohort=None;loaded_ds=None;features=None
    for ds,protocol,seed in PLAN:
        CFG['seed']=seed;out=RUN_DIR/ds/protocol/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
        if blocked:
            route_status.append(dict(dataset=ds,protocol=protocol,seed=seed,execution='DEFERRED',scientific_gate='HOLD',reason='A preceding fit did not satisfy the diagnostic criteria'));continue
        try:
            if loaded_ds!=ds:
                cohort=None;gc.collect();torch.cuda.empty_cache();idir=RUN_DIR/ds/'inventory';idir.mkdir(parents=True,exist_ok=True);mark=idir/'COMPLETE.json'
                if not mark.exists():
                    (_,_,_),iprof=profile(lambda:inventory(ARCHIVES[ds],ds,idir));js(idir/'inventory_profile.json',iprof);js(mark,dict(run_hash=RUN_HASH,cohort_sha=file_sha(idir/'cohort.csv'),report_sha=file_sha(idir/'inventory.json')))
                prev=checked_json(mark);assert prev['run_hash']==RUN_HASH and prev['cohort_sha']==file_sha(idir/'cohort.csv') and prev['report_sha']==file_sha(idir/'inventory.json')
                report=checked_json(idir/'inventory.json');features=report['schema']['features'];cohort=pd.read_csv(idir/'cohort.csv',dtype={k:str for k in ['_id','_file','_family','_raw_label','_src','_dst']},float_precision='round_trip')
                assert cohort._id.is_unique and len(cohort)==report['cohort_rows']==CFG['cohort'];assert file_sha(idir/'cohort.csv')==SOURCE_SELECTION[ds]['cohort_csv_sha256'];prior_ids,prior_groups,_=prior_exclusions(ds);assert not set(cohort._id)&prior_ids and not np.isin(signatures(cohort,features),prior_groups).any();del prior_ids,prior_groups
                loaded_ds=ds;print(ds,'evaluation cohort',len(cohort),'families',report['cohort_families'],flush=True)
            print('Starting',ds,protocol,seed,flush=True);m,g=run_route(cohort,features,ds,protocol,out);all_metrics.append(m);route_status.append(dict(dataset=ds,protocol=protocol,**g));blocked=g['scientific_gate']!='PASS'
            for stale in ('execution_failure.json','sampler_gate_hold.json'):
                if (out/stale).exists():(out/stale).unlink()
        except SamplerHold as e:
            failure=dict(dataset=ds,protocol=protocol,seed=seed,execution='HOLD',scientific_gate='HOLD',reason=str(e));js(out/'sampler_gate_hold.json',failure);route_status.append(failure);blocked=True;print(str(e),flush=True)
        except Exception as e:
            traceback.print_exc();failure=dict(dataset=ds,protocol=protocol,seed=seed,execution='FAIL',scientific_gate='HOLD',reason=repr(e),traceback=traceback.format_exc());js(out/'execution_failure.json',failure);route_status.append(failure);blocked=True
        finally:
            gc.collect();torch.cuda.empty_cache();js(RUN_DIR/'route_status.json',route_status)
    CFG['seed']=42
    js(RUN_DIR/'route_status.json',route_status)
    combined=pd.concat(all_metrics,ignore_index=True) if all_metrics else pd.DataFrame()
    if len(combined):csv(RUN_DIR/'performance_metrics.csv',combined)
    expected={(d,p,s,m) for d,p,s in PLAN for m in ORIGINAL+(EXTRA if p=='primary' and s==42 else [])};assert len(expected)==58
    actual_test=combined[combined.split=='test'] if len(combined) else pd.DataFrame();actual=set(zip(actual_test.dataset,actual_test.protocol,actual_test.seed,actual_test.model)) if len(actual_test) else set()
    complete=len(route_status)==12 and all(x['execution']=='PASS' for x in route_status) and len(actual_test)==58 and actual==expected
    js(RUN_DIR/'execution_gate.json',dict(execution_status='PASS' if complete else 'PARTIAL',scientific_gate='PASS' if complete and all(x['scientific_gate']=='PASS' for x in route_status) else 'HOLD',routes=route_status,expected_test_model_routes=58,actual_test_model_routes=len(actual_test),expected_sampler_routes=14,complete_evidence=False,reason='Prediction and posterior validation pending'))
    print('Execution', 'PASS' if complete else 'HOLD', 'test-model routes',len(actual_test),'of 58',flush=True)
    if len(actual_test):print(actual_test[['dataset','protocol','seed','model','n','accuracy','balanced_accuracy','ece','auroc','nll','risk_auroc']].round(5).to_string(index=False))

    execution=checked_json(RUN_DIR/'execution_gate.json');audit_rows=[];sampler_rows=[];audit_error=None;valid=False;allrows=[];split_checks=[]
    try:
        for ds,protocol,seed in PLAN:
            out=RUN_DIR/ds/protocol/f'seed{seed}';mark=out/'COMPLETE.json'
            if not mark.exists():continue
            c=checked_json(mark);assert c['run_hash']==RUN_HASH and c['seed']==seed and c['gate']['scientific_gate']=='PASS'
            for f,h in c['files'].items():assert file_sha(out/f)==h
            shared=out.parent/'shared';assert c['shared_manifest_sha']==file_sha(shared/'split_graph_manifest.json');sp=checked_json(shared/'split_graph_manifest.json')
            frames={k:pd.read_csv(shared/f'{k}_split.csv',dtype={'_id':str,'_raw_label':str,'exact_feature_signature':str}) for k in ('train','validation','test')}
            for k,df in frames.items():assert df._id.is_unique and df._y.nunique()==2 and ids_hash(df._id)==sp['graph'][k]['row_ids_hash']
            for a,b in [('train','validation'),('train','test'),('validation','test')]:
                assert not set(frames[a]._id)&set(frames[b]._id) and not set(frames[a].exact_feature_signature)&set(frames[b].exact_feature_signature)
                if ds=='CIC':assert not set(frames[a]._file)&set(frames[b]._file)
            if ds=='CIC' and protocol=='holdout':assert all('DDoS' not in set(frames[k]._family) for k in ('train','validation')) and 'DDoS' in set(frames['test']._family)
            if ds=='NF' and protocol=='holdout':assert sp['held']['type']=='temporal'
            hf=pd.read_csv(shared/'head_subset.csv',dtype={'_id':str});assert set(hf._id)<=set(frames['train']._id) and ids_hash(hf._id)==c['head_subset_hash'];assert len(hf)==min(CFG['head_n'],len(frames['train']))
            split_checks.append(dict(dataset=ds,protocol=protocol,seed=seed,train=len(frames['train']),validation=len(frames['validation']),test=len(frames['test']),head=len(hf),exact_overlap=0,status='PASS'))
            m=pd.read_csv(out/'metrics.csv',float_precision='round_trip');assert len(m)==2*len(c['models'])+2 and not m.duplicated(['model','split']).any();allrows.append(m)
            for model in c['models']:
                v=pd.read_csv(out/f'{model}_validation_predictions.csv',float_precision='round_trip');th=validation_threshold(v.y.to_numpy(),v.p_attack.to_numpy());rr=m[m.model==model]
                assert np.allclose(rr.operating_threshold,th,rtol=1e-12,atol=1e-14),'Operating threshold does not match validation-only selection'
            ts=checked_json(out/'temperature.json');assert ts['T']>0 and ts['validation_nll_after']<=ts['validation_nll_before']+1e-10
            for k in ('validation','test'):
                near=pd.read_csv(shared/f'{k}_nearest_distance.csv',dtype={'row_id':str},float_precision='round_trip');kept=near[near.retained];threshold=sp['near_duplicates'][k]['threshold'];assert kept.row_id.tolist()==frames[k]._id.tolist() and (kept.distance_to_train>threshold).all()
                if k=='test':assert (kept.distance_to_validation>threshold).all()
            if ds=='NF' and protocol=='holdout':
                times={k:pd.to_numeric(df._time,errors='coerce') for k,df in frames.items()}
                if any(t.isna().any() for t in times.values()):times={k:pd.to_datetime(df._time,errors='raise',utc=True) for k,df in frames.items()}
                assert times['train'].max()<times['validation'].min() and times['validation'].max()<times['test'].min()
            for _,r in m.iterrows():audit_rows.append(dict(dataset=ds,protocol=protocol,seed=seed,**audit_predictions(out,r,frames[r.split])))
            for nm in c['gate']['samplers']:
                sr=checked_json(out/f'{nm}_sampler.json');sm=checked_json(out/nm/'COMPLETE.json');assert sr['sampler_gate'] and sm['sha']==file_sha(out/f'{nm}_draws.npz') and sm['report_sha']==file_sha(out/f'{nm}_sampler.json')
                with np.load(out/f'{nm}_diagnostic_probes.npz',allow_pickle=False) as f:arr=f['draws'];pp=f['probability_probe'];ll=f['log_likelihood_probe']
                with np.load(out/f'{nm}_draws.npz',allow_pickle=False) as f:assert np.array_equal(f['draws'],arr)
                tab,diag=diagnostics(arr,pp,ll);assert diag['diagnostics_pass'] and arr.shape[0]==CFG['chains'] and arr.shape[1]==sr['retained_per_chain'];close(diag['max_rhat'],sr['diagnostics']['max_rhat'],'Rhat');close(diag['min_ess'],sr['diagnostics']['min_ess'],'ESS')
                assert sr['max_noise_spectral_ratio']<SCFG['noise_spectral_limit'] and sr['batch']<sr['allocation']['population']
                if sr['internal_reference_required']:assert sr['internal_reference_pass']
                sampler_rows.append(dict(dataset=ds,protocol=protocol,seed=seed,sampler=nm,step=sr['step'],batch=sr['batch'],friction=sr['friction'],chains=arr.shape[0],draws_per_chain=arr.shape[1],sampled_parameters=arr.shape[2],max_rhat=diag['max_rhat'],min_ess=diag['min_ess'],max_noise_spectral_ratio=sr['max_noise_spectral_ratio'],status='PASS'))
            if protocol=='primary' and seed==42:
                res=pd.read_csv(out/'inference_resource_profile.csv');med=res[res.stage=='end_to_end_median'];assert set(med.model)==set(c['models']);matched=res[(res.sample_budget=='matched_draw_count')&(res.stage=='cached_head_median')];assert len(matched)==2 and matched.posterior_draws.nunique()==1
        valid=bool(execution['scientific_gate']=='PASS' and len(audit_rows)==140 and len(sampler_rows)==14 and len(split_checks)==12)
        if execution['scientific_gate']=='PASS':assert valid,(len(audit_rows),len(sampler_rows),len(split_checks))
    except Exception as e:
        traceback.print_exc();audit_error=dict(error=repr(e),traceback=traceback.format_exc());valid=False
    for name,rows in [('prediction_audit',audit_rows),('sampler_diagnostics_summary',sampler_rows),('split_audit',split_checks)]:
        if rows:csv(RUN_DIR/f'{name}.csv',pd.DataFrame(rows))
    # Only aggregate the complete evaluation schedule; partial data must not be presented as a five-seed result.
    if valid:
        full=pd.concat(allrows,ignore_index=True);csv(RUN_DIR/'performance_metrics.csv',full);test=full[full.split=='test'].copy();csv(RUN_DIR/'test_metrics_all_seeds.csv',test)
        original=test[(test.protocol=='primary')&test.model.isin(ORIGINAL)];assert len(original)==40
        metrics_cols=['accuracy','balanced_accuracy','benign_recall','precision','recall','f1','mcc','auroc','aupr_ap','ece','mce','nll','entropy_mean','risk_auroc','risk_aupr_ap','risk_fpr95','operating_balanced_accuracy','operating_benign_recall','operating_attack_recall']
        rows=[];diff=[]
        for (ds,model),g in original.groupby(['dataset','model'],sort=False):
            assert sorted(g.seed.tolist())==sorted(SEEDS)
            for key in metrics_cols:
                v=g[key].dropna();rows.append(dict(dataset=ds,model=model,metric=key,n_seeds=len(v),mean=v.mean(),sd=v.std(ddof=1),median=v.median(),minimum=v.min(),maximum=v.max()))
            if model!='SGH_GraphBNN':
                sg=original[(original.dataset==ds)&(original.model=='SGH_GraphBNN')].set_index('seed');gg=g.set_index('seed')
                for key in metrics_cols:
                    v=(sg[key]-gg[key]).dropna();diff.append(dict(dataset=ds,comparison=model,metric=key,n_seeds=len(v),mean_difference=v.mean(),sd_difference=v.std(ddof=1),minimum_difference=v.min(),maximum_difference=v.max()))
        csv(RUN_DIR/'five_seed_descriptive_statistics.csv',pd.DataFrame(rows));csv(RUN_DIR/'paired_descriptive_differences.csv',pd.DataFrame(diff));csv(RUN_DIR/'seed42_comparisons.csv',test[(test.protocol=='primary')&(test.seed==42)]);csv(RUN_DIR/'generalization_metrics.csv',test[test.protocol=='holdout'])
        paired_statistics(RUN_DIR/'test_metrics_all_seeds.csv', RUN_DIR/'statistics')
        # Evidence-driven plots from actual per-seed data. 
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for i,ds in enumerate(('NF','CIC')):
            for j,key in enumerate(('ece','auroc')):
                a=axes[i,j];g=original[original.dataset==ds]
                for idx,model in enumerate(ORIGINAL):
                    v=g[g.model==model][key].to_numpy();a.scatter(np.full(len(v),idx),v,s=20,alpha=.7);a.plot(idx,v.mean(),'k_',ms=14)
                a.set(xticks=np.arange(4),xticklabels=['GraphSAGE','Temp. GS','MC Dropout','SGH-GraphBNN'],ylabel=key.upper(),title=ds);a.tick_params(axis='x',rotation=15)
        fig.tight_layout();fig.savefig(RUN_DIR/'five_seed_calibration_discrimination.png',dpi=300,bbox_inches='tight');plt.close(fig)
    gate=dict(execution_status=execution['execution_status'],scientific_gate='PASS' if valid else 'HOLD',complete_evidence=bool(valid),expected_test_model_routes=58,actual_test_model_routes=execution['actual_test_model_routes'],expected_prediction_records=140,verified_prediction_records=len(audit_rows),expected_sampler_routes=14,verified_sampler_routes=len(sampler_rows),verified_split_routes=len(split_checks),error=audit_error,routes=execution['routes'])
    js(RUN_DIR/'validation_summary.json',gate)
    # Export selected posterior draws, predictions, split metadata and diagnostic summaries.
    # Exclude restart states and redundant failed-candidate arrays.
    artifact_rows=[];export_files=[]
    for f in sorted(RUN_DIR.rglob('*')):
        if not f.is_file() or f.name.endswith(('.tmp','.bak','.zip')) or f.name=='persistent_artifacts.json' or f.name=='evidence_manifest.json':continue
        rel=str(f.relative_to(RUN_DIR));parts=f.relative_to(RUN_DIR).parts
        if f.suffix in ('.npz','.pt','.joblib') and 'progress' not in f.name and 'candidate_' not in rel:
            artifact_rows.append(dict(path=rel,bytes=f.stat().st_size,sha256=file_sha(f)))
        if f.name=='cohort.csv' or 'progress' in f.name:continue
        selected=f.suffix.lower() in ('.json','.csv','.png','.py') or f.name.endswith(('_draws.npz','_diagnostic_probes.npz')) or f.name=='reference_posterior.npz'
        if selected:export_files.append(f)
    js(RUN_DIR/'persistent_artifacts.json',artifact_rows);export_files.append(RUN_DIR/'persistent_artifacts.json')
    js(RUN_DIR/'evidence_manifest.json',[dict(path=str(f.relative_to(RUN_DIR)),bytes=f.stat().st_size,sha256=file_sha(f)) for f in export_files]);export_files.append(RUN_DIR/'evidence_manifest.json')
    if not valid:
        raise RuntimeError('Experiment incomplete or validation unsuccessful; inspect validation_summary.json and per-fit diagnostics.')
    HANDOFF=RUN_DIR/'SGH-GraphBNN-reproduction-evidence.zip'
    def create_handoff(path):
        with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for f in export_files:z.write(f,arcname=str(f.relative_to(RUN_DIR)))
    atomic(HANDOFF,create_handoff)
    with zipfile.ZipFile(HANDOFF) as z:assert z.testzip() is None and 'validation_summary.json' in z.namelist()
    print('Evidence archive:',HANDOFF,'MiB',round(HANDOFF.stat().st_size/2**20,2),flush=True)
    print('Validation:',gate['scientific_gate'],'verified predictions:',len(audit_rows),'verified samplers:',len(sampler_rows),flush=True)


def cli():
    parser = argparse.ArgumentParser(description='SGH-GraphBNN experimental evaluation')
    parser.add_argument('--data-dir', default='data', help='Directory containing both dataset ZIP archives')
    parser.add_argument('--output-dir', default='results', help='Directory for generated artifacts and checkpoints')
    parser.add_argument('--nf-archive', help='Path to NF-ToN-IoT-v3 ZIP archive')
    parser.add_argument('--cic-archive', help='Path to CICIoT2023 ZIP archive')
    parser.add_argument('--check-inputs', action='store_true', help='Verify source archive member metadata and exit')
    parser.add_argument('--self-test', action='store_true', help='Run mathematical sampler checks and exit')
    args = parser.parse_args()
    main(**vars(args))


if __name__ == '__main__':
    cli()
