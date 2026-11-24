"""Validation curve of saved CycleGAN checkpoints (inference only; read-only on checkpoints).

For each iter_*/latest G_A of one experiment: parameter finiteness, then validation slide-macro pixel
PCC (per slide: pooled pixels per channel, mean over finite channels; then mean over slides) with
predictions quantized like inference (denormalize to uint8). Uses the training dataset class with
phase=valid, so input/target transforms are exactly the training ones. Validation is a fixed random
subset (seed 0, at most MAX patches).
Run from the implementation directory (or with it on PYTHONPATH).
usage: python selection/cg_valcurve.py CKPT_DIR OUT_JSON MAX [DATAROOT]
  CKPT_DIR  experiment directory with train_opt.txt and *_net_G_A.pth (e.g. checkpoints/<name>)
  MAX       maximum number of validation patches (2000 in the benchmark)
  DATAROOT  optional dataroot override when the path in train_opt.txt is not available
"""
import glob, json, os, re, sys, tempfile, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ck, outp, MAX = sys.argv[1], sys.argv[2], int(sys.argv[3])
ROOT = sys.argv[4] if len(sys.argv) > 4 else None  # dataroot override when the training path no longer exists
opts = {}
for line in open(os.path.join(ck, 'train_opt.txt')):
    m = re.match(r'\s*(\w+):\s*(\S*)', line)
    if m: opts[m.group(1)] = m.group(2)
argv = ['x', '--dataroot', ROOT or opts['dataroot'], '--dataset_mode', opts['dataset_mode'], '--model', 'cycle_gan', '--phase', 'valid',
        '--input_nc', opts['input_nc'], '--output_nc', opts['output_nc'], '--panel_key', opts.get('panel_key', 'panel-1'),
        '--ngf', opts['ngf'], '--netG', opts['netG'], '--norm', opts['norm'], '--init_type', opts['init_type'],
        '--preprocess', opts['preprocess'], '--crop_size', opts['crop_size'], '--direction', opts['direction'], '--display_id', '0',
        '--checkpoints_dir', tempfile.mkdtemp(prefix='cg_valcurve_'), '--name', 'valcurve', '--gpu_ids', '-1']
if opts.get('no_dropout') == 'True': argv.append('--no_dropout')
sys.argv = argv
from options.train_options import TrainOptions
from data import find_dataset_using_name
from models import networks
opt = TrainOptions().parse(); opt.isTrain = False
ds = find_dataset_using_name(opt.dataset_mode)(opt)
n = len(ds); idx = np.sort(np.random.RandomState(0).choice(n, min(MAX, n), replace=False))
df = ds.df.reset_index(drop=True)
slide_col = 'slide_name' if 'slide_name' in df.columns else None
slides = [str(df.loc[i, slide_col]) if slide_col else os.path.dirname(df.loc[i, 'image_path']) for i in idx]
names = sorted(set(slides)); sidx = torch.tensor([names.index(s) for s in slides])
C = int(opts['output_nc']); dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# load once (uint8 targets to bound memory), reuse for every checkpoint
A = []; Bq = []
for k, i in enumerate(idx):
    x = ds[int(i)]; A.append(x['A'].half()); Bq.append(((x['B'] + 1) / 2 * 255).round().to(torch.uint8))
A = torch.stack(A); Bq = torch.stack(Bq)
print('valid subset', len(idx), 'of', n, 'slides', len(names), flush=True)


def it_of(p):
    m = re.search(r'iter_(\d+)_net_G_A', p); return int(m.group(1)) if m else 10 ** 9


res = []
for p in sorted(glob.glob(os.path.join(ck, '*_net_G_A.pth')), key=it_of):
    net = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout, opt.init_type, opt.init_gain, [])
    sd = torch.load(p, map_location='cpu'); sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    finite = all(torch.isfinite(v).all() for v in sd.values() if torch.is_tensor(v) and v.is_floating_point())
    r = dict(ckpt=os.path.basename(p), iter=it_of(p), params_finite=bool(finite))
    if finite:
        net.load_state_dict(sd, strict=False); net = net.to(dev).eval()
        acc = torch.zeros(len(names), 6, C, dtype=torch.float64); t0 = time.time()
        with torch.no_grad():
            for s in range(0, len(idx), 8):
                y = net(A[s:s + 8].to(dev).float()).float().cpu()
                pq = ((y + 1) / 2 * 255).clamp(0, 255).round().double(); g = Bq[s:s + 8].double()
                st = torch.stack([torch.full_like(pq.sum((2, 3)), pq.shape[2] * pq.shape[3]), pq.sum((2, 3)), g.sum((2, 3)),
                                  (pq * pq).sum((2, 3)), (g * g).sum((2, 3)), (pq * g).sum((2, 3))], 1)
                acc.index_add_(0, sidx[s:s + 8], st)
        a = acc.numpy(); nn_ = a[:, 0]
        cov = a[:, 5] / nn_ - a[:, 1] * a[:, 2] / nn_ ** 2; vp = a[:, 3] / nn_ - (a[:, 1] / nn_) ** 2; vg = a[:, 4] / nn_ - (a[:, 2] / nn_) ** 2
        with np.errstate(all='ignore'): pc = cov / np.sqrt(vp * vg)
        pc = np.where(np.isfinite(pc), pc, np.nan)
        with np.errstate(all='ignore'): per = np.nanmean(pc, 1)
        r.update(slide_macro_pixel_pcc=None if np.all(np.isnan(per)) else float(np.nanmean(per)),
                 per_channel_mean_pcc=[None if np.isnan(x) else round(float(x), 4) for x in np.nanmean(pc, 0)],
                 pred_mean_over_gt_mean=float(a[:, 1].sum() / max(a[:, 2].sum(), 1e-9)), seconds=round(time.time() - t0, 1))
    res.append(r); print(json.dumps({k: v for k, v in r.items() if k != 'per_channel_mean_pcc'}), flush=True)
    json.dump(dict(ckpt_dir=ck, dataroot_used=ROOT or opts['dataroot'], dataroot_trained=opts['dataroot'], n_valid_total=n, n_valid_used=len(idx), n_slides=len(names), results=res), open(outp, 'w'), indent=1)
