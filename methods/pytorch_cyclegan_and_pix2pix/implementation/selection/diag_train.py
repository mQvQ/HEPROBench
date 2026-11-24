"""Instrumented CycleGAN training (diagnostic copy; production code untouched).

Same data pipeline, model, losses and update order as train.py / CycleGANModel.optimize_parameters.
Adds: fixed seed, per-iteration finite checks and statistics, last-good snapshot, and on the first
non-finite value a replay of that iteration from the snapshot with module hooks + autograd anomaly
detection to locate the first offending operation. Stops after the first failure.
Run from the implementation directory (or with it on PYTHONPATH).
usage: python selection/diag_train.py OUTDIR SEED N_ITERS -- <train.py options>
example (HEMIT, batch 1, saves every 5000 iterations as iter_<N>):
  python selection/diag_train.py /path/to/diag/hemit_seed3 3 30000 -- --dataroot /path/to/hemit \
    --name hemit_diag_bs1_seed3 --checkpoints_dir /path/to/diag/ckpt --model cycle_gan --dataset_mode HE2SP \
    --input_nc 3 --output_nc 3 --batch_size 1 --n_iters 30000 --n_iters_decay 0 --lambda_identity 0 \
    --preprocess crop --no_flip --save_by_iter --save_epoch_freq 0 --save_latest_freq 100000000 --display_id 0 --no_html
"""
import copy, json, os, random, sys, time
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

out, seed, n_iters = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv = ['train.py'] + sys.argv[sys.argv.index('--') + 1:]
os.makedirs(out, exist_ok=True)
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
from options.train_options import TrainOptions
from data import create_dataset
from models import create_model

opt = TrainOptions().parse()
dataset = create_dataset(opt); model = create_model(opt); model.setup(opt)
nets = {n: getattr(model, 'net' + n) for n in ['G_A', 'G_B', 'D_A', 'D_B']}
log = open(os.path.join(out, 'diag.jsonl'), 'w')


def gnorm(net):
    s = 0.0
    for p in net.parameters():
        if p.grad is not None: s += float(p.grad.detach().float().pow(2).sum())
    return s ** 0.5


def finite_params(net): return all(torch.isfinite(p).all() for p in net.parameters())


def stat(t): t = t.detach(); return [float(t.min()), float(t.max()), float(t.abs().mean())]


def snapshot():
    cpu = lambda sd: {k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in sd.items()}
    def ocpu(o):
        o = copy.deepcopy(o)
        for st in o['state'].values():
            for k, v in st.items():
                if torch.is_tensor(v): st[k] = v.cpu()
        return o
    return dict(nets={n: cpu(m.state_dict()) for n, m in nets.items()},
                optG=ocpu(model.optimizer_G.state_dict()), optD=ocpu(model.optimizer_D.state_dict()),
                poolA=[x.cpu().clone() for x in model.fake_A_pool.images], poolB=[x.cpu().clone() for x in model.fake_B_pool.images],
                nA=model.fake_A_pool.num_imgs, nB=model.fake_B_pool.num_imgs, rnd=random.getstate(), trng=torch.get_rng_state(),
                crng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore(s):
    for n, m in nets.items(): m.load_state_dict(s['nets'][n])
    model.optimizer_G.load_state_dict(s['optG']); model.optimizer_D.load_state_dict(s['optD'])
    dev = model.real_A.device if hasattr(model, 'real_A') else torch.device('cuda')
    model.fake_A_pool.images = [x.to(dev) for x in s['poolA']]; model.fake_B_pool.images = [x.to(dev) for x in s['poolB']]
    model.fake_A_pool.num_imgs = s['nA']; model.fake_B_pool.num_imgs = s['nB']
    random.setstate(s['rnd']); torch.set_rng_state(s['trng'])
    if s['crng']: torch.cuda.set_rng_state_all(s['crng'])


def step(check):
    """One iteration exactly as optimize_parameters, with checks between phases. Returns (record, failure)."""
    r = {}
    def chk(name, ok):
        if not ok and 'fail' not in r: r['fail'] = name
    chk('input_A', torch.isfinite(model.real_A).all()); chk('input_B', torch.isfinite(model.real_B).all())
    model.forward()
    for k in ['fake_B', 'rec_A', 'fake_A', 'rec_B']: v = getattr(model, k); r[k] = stat(v); chk(k, torch.isfinite(v).all())
    model.set_requires_grad([model.netD_A, model.netD_B], False)
    model.optimizer_G.zero_grad(); model.backward_G()
    for k in ['loss_G_A', 'loss_G_B', 'loss_cycle_A', 'loss_cycle_B']: r[k] = float(getattr(model, k)); chk(k, np.isfinite(r[k]))
    r['gn_G_A'], r['gn_G_B'] = gnorm(model.netG_A), gnorm(model.netG_B); chk('grad_G', np.isfinite(r['gn_G_A'] + r['gn_G_B']))
    model.optimizer_G.step(); chk('params_G', finite_params(model.netG_A) and finite_params(model.netG_B))
    model.set_requires_grad([model.netD_A, model.netD_B], True)
    model.optimizer_D.zero_grad(); model.backward_D_A(); model.backward_D_B()
    r['loss_D_A'], r['loss_D_B'] = float(model.loss_D_A), float(model.loss_D_B); chk('loss_D', np.isfinite(r['loss_D_A'] + r['loss_D_B']))
    r['gn_D_A'], r['gn_D_B'] = gnorm(model.netD_A), gnorm(model.netD_B); chk('grad_D', np.isfinite(r['gn_D_A'] + r['gn_D_B']))
    model.optimizer_D.step(); chk('params_D', finite_params(model.netD_A) and finite_params(model.netD_B))
    return r


it = 0; dit = iter(dataset); t0 = time.time()
while it < n_iters:
    model.update_learning_rate(current_iter=it)  # as train.py: before fetching, with the pre-increment counter
    try: data = next(dit)
    except StopIteration: dit = iter(dataset); data = next(dit)
    it += 1
    snap = snapshot(); model.set_input(data)
    r = step(True); r['it'] = it; r['A_paths'] = list(data['A_paths'])[:2]
    if 'fail' not in r and it % 10: r.pop('A_paths')
    log.write(json.dumps(r) + '\n')
    if it % 50 == 0: log.flush(); print(it, round(time.time() - t0), 's', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k.startswith(('loss', 'gn'))}, flush=True)
    if it % 5000 == 0: model.save_networks('iter_%d' % it)
    if 'fail' in r:
        log.flush()
        bstat = {'A': stat(data['A']), 'B': stat(data['B']), 'B_per_ch': [stat(data['B'][:, c]) for c in range(data['B'].shape[1])]}
        rep = dict(it=it, fail=r['fail'], record=r, batch_A_paths=list(data['A_paths']), batch_B_paths=list(data['B_paths']), batch_stats=bstat)
        # replay the failing iteration from the last-good state, locating the first non-finite module output / backward op
        restore(snap); model.set_input(data); first = []
        def hook(name):
            def h(m, i, o):
                if not first and isinstance(o, torch.Tensor) and not torch.isfinite(o).all():
                    first.append(dict(module=name, type=type(m).__name__,
                                      in_stats=[stat(x) for x in i if isinstance(x, torch.Tensor)], in_finite=[bool(torch.isfinite(x).all()) for x in i if isinstance(x, torch.Tensor)]))
            return h
        hs = [m.register_forward_hook(hook(f'{n}.{mn}')) for n, net in nets.items() for mn, m in net.named_modules()]
        try:
            with torch.autograd.detect_anomaly(): r2 = step(True)
            rep['replay'] = dict(record=r2, first_nonfinite_forward=first)
        except Exception as e:
            rep['replay'] = dict(anomaly=repr(e)[:3000], first_nonfinite_forward=first)
        for h in hs: h.remove()
        torch.save(dict(snapshot=snap, batch=data), os.path.join(out, 'failure_state.pt'))
        json.dump(rep, open(os.path.join(out, 'failure.json'), 'w'), indent=1, default=str)
        print('FAILURE', json.dumps(rep, default=str)[:3000], flush=True); break
else:
    print('COMPLETED without non-finite values', it, flush=True)
json.dump(dict(done=True, it=it), open(os.path.join(out, 'done.json'), 'w'))
