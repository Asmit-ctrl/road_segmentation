"""Train and evaluate both road models using one DeepGlobe mount."""
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from . import core
from .metrics import aggregate, image_metrics, paired_bootstrap_delta
from .scratch_models import MambaUNet, SIZE, junction_target, training_loss


MODELS = ('Mamba-UNet', 'Mamba-UNet + C2')
POLICIES = [('utility', threshold, risk) for threshold in (.15,.30,.50,.65)
            for risk in (.05,.25,1.,None)] + [('score',1.01,None)]


def data_file(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        writer(stream)
    temporary.replace(path)


def save(path, value):
    data_file(path, lambda stream: stream.write(json.dumps(value, indent=2, allow_nan=False).encode()))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_npz(path, **values):
    data_file(path, lambda stream: np.savez_compressed(stream, **values))


def read_rgb(path):
    with Image.open(path) as img:
        return np.array(img.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR))


class Roads(Dataset):
    def __init__(self, rows, masks, augment):
        self.rows, self.masks, self.augment = rows, masks, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sid, path = self.rows[i]
        rgb = read_rgb(path)
        with np.load(self.masks / f'{sid}.npz', allow_pickle=False) as cached:
            mask, junction = cached['mask'], cached['junction']
        if self.augment:
            k = int(torch.randint(4, (1,)).item())
            rgb, mask, junction = (np.rot90(x,k) for x in (rgb,mask,junction))
            if torch.rand(()).item() < .5:
                rgb, mask, junction = (np.flip(x,axis=1) for x in (rgb,mask,junction))
        return (torch.from_numpy(rgb.copy()).permute(2,0,1),
                torch.from_numpy(mask.copy())[None], torch.from_numpy(junction.copy())[None])


def route_approval(path, wide, seed, truth, labels, distance, nearest):
    ends = path[[0,-1]]
    roots = labels[tuple(nearest[:,ends[:,0],ends[:,1]])]
    added = wide[~seed.ravel()[wide]]
    return bool(len(added) and roots[0] and roots[0] == roots[1] and
                (distance[tuple(ends.T)] <= 3).all() and truth.ravel()[added].mean() >= .8)


def pair_counts(mask, reference, before):
    joined = core.joined(mask, reference)
    positive = reference[2]
    return (int((joined & positive & ~before).sum()),
            int((joined & ~positive & ~before).sum()))


def counterfactuals(seed, truth, paths):
    """Measure the change caused by adding each connected route in isolation."""
    reference = core.pair_labels(truth)
    points, pairs, positive = reference
    before = core.joined(seed, reference)
    seed_components = ndi.label(seed,core.STRUCT)[0]
    point_roots = seed_components[tuple(points.T)]
    points_flat = np.ravel_multi_index(points.T,seed.shape)
    truth_components = ndi.label(truth,core.STRUCT)[0]
    distance, nearest = ndi.distance_transform_edt(~truth, return_indices=True)
    tp, union = int((seed&truth).sum()), int((seed|truth).sum())
    baseline_iou = tp/max(1,union)
    outcomes, approvals = [], []
    for path in paths:
        wide = core.candidate_pixels(path)
        added = wide[~seed.ravel()[wide]]
        correct = int(truth.ravel()[added].sum())
        touched = core.footprint_components(seed_components,wide)
        # A connected route merges precisely the adjacent components and its own pixels.
        reachable = np.isin(point_roots, list(touched)) | np.isin(points_flat, wide)
        newly_joined = reachable[pairs].all(1) & ~before
        outcomes.append([(tp+correct)/max(1,union+len(added)-correct)-baseline_iou,
                         int((newly_joined & positive).sum()), int((newly_joined & ~positive).sum())])
        approvals.append(route_approval(path,wide,seed,truth,truth_components,distance,nearest))
    return np.asarray(outcomes,dtype=float).reshape(-1,3), np.asarray(approvals,dtype=bool)


def compact_routes(paths):
    return (np.concatenate(paths).astype(np.int16) if paths else np.empty((0,2),np.int16),
            np.r_[0,np.cumsum([len(path) for path in paths])])


def unpack_routes(data):
    return [data['paths'][left:right].astype(np.int32) for left,right in
            zip(data['offsets'][:-1],data['offsets'][1:])]


class Study:
    def __init__(self, inputs, work, seed, epochs, gnn_epochs, batch, workers, risk_budget,
                 *, max_tiles=None, resource_check=None):
        self.inputs, self.work = Path(inputs), Path(work)
        self.seed, self.epochs, self.gnn_epochs = seed, epochs, gnn_epochs
        self.batch, self.workers, self.risk_budget = batch, workers, risk_budget
        self.max_tiles = max_tiles
        self.resource_check = resource_check or (lambda: None)
        if min(epochs, gnn_epochs, batch) < 1 or workers < 0:
            raise ValueError('Epoch and batch counts must be positive and workers nonnegative.')
        if not torch.cuda.is_available():
            raise RuntimeError('Enable a GPU accelerator in Kaggle settings.')
        self.device = torch.device('cuda')
        self.masks = self.work/'training_targets'
        torch.set_num_threads(2)
        self.work.mkdir(parents=True, exist_ok=True)

    def prepare(self):
        images, masks = {}, {}
        for file in self.inputs.rglob('*'):
            if file.is_file():
                if file.stem.endswith('_sat'):
                    key, bank = file.stem[:-4], images
                elif file.stem.endswith('_mask'):
                    key, bank = file.stem[:-5], masks
                else:
                    continue
                if key in bank:
                    raise ValueError(f'Multiple files for {key}. Attach one DeepGlobe dataset copy.')
                bank[key] = file
        paired = sorted(set(images) & set(masks))
        if len(paired)<100:
            raise ValueError(f'Found {len(paired)} labeled pairs. Attach the full DeepGlobe Road Extraction dataset.')
        print(f'Found {len(paired):,} labeled pairs and {len(set(images)-set(masks)):,} images without masks.',flush=True)
        if self.max_tiles is not None:
            if self.max_tiles < 20:
                raise ValueError('The smoke run needs at least 20 tiles for separate cohorts.')
            paired = sorted(np.random.default_rng(self.seed).choice(
                paired, size=min(self.max_tiles,len(paired)), replace=False).tolist())
            print(f'SMOKE only: selected {len(paired)} labeled pairs. Scores are diagnostic.',flush=True)
        fingerprint_file = self.work/'dataset_fingerprints.json'
        fingerprints = read(fingerprint_file) if fingerprint_file.exists() else {}
        seen = {}
        rows = {}
        for i,sid in enumerate(tqdm(paired,desc='Index labeled tiles and prepare junction targets',unit='tile')):
            self.resource_check()
            target = self.masks/f'{sid}.npz'
            stat = [images[sid].stat().st_size,masks[sid].stat().st_size]
            if sid not in fingerprints or fingerprints[sid]['bytes'] != stat or not target.exists():
                with Image.open(images[sid]) as image:
                    rgb = np.asarray(image.convert('RGB'))
                    digest = hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
                with Image.open(masks[sid]) as image:
                    native = np.asarray(image.convert('L'))>127
                    mask = np.array(image.convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>127
                mask_digest = hashlib.sha256(str(native.shape).encode()+native.tobytes()).hexdigest()
                save_npz(target,mask=mask,junction=junction_target(mask))
                fingerprints[sid] = dict(rgb=digest,mask=mask_digest,bytes=stat)
            item = fingerprints[sid]
            if item['rgb'] in seen:
                if seen[item['rgb']] != item['mask']:
                    raise ValueError(f'Duplicate imagery with conflicting masks for {sid}.')
            else:
                seen[item['rgb']] = item['mask']
                rows[sid] = images[sid]
            if i%100==0: save(fingerprint_file,fingerprints)
        save(fingerprint_file,fingerprints)
        ids = np.random.default_rng(self.seed).permutation(sorted(rows)).tolist()
        n = len(ids)//10
        self.splits = dict(test=ids[:n], validation=ids[n:2*n], c2_train=ids[2*n:3*n],
                           gnn_train=ids[3*n:4*n], segmentation_train=ids[4*n:])
        self.rows = rows
        module_signature = hashlib.sha256(b''.join(p.read_bytes() for p in
            sorted(Path(__file__).parent.rglob('*.py')))).hexdigest()
        protocol = dict(initialization='random', seed=self.seed, resolution=SIZE, epochs=self.epochs,
                        gnn_epochs=self.gnn_epochs,batch=self.batch,workers=self.workers,
                        subset_limit=self.max_tiles,
                        risk_budget=self.risk_budget, data={k:fingerprints[k] for k in paired},
                        splits=self.splits,source_sha256=module_signature)
        location = self.work/'protocol.json'
        if location.exists() and read(location) != protocol:
            raise RuntimeError('The current settings or data differ from this run. Choose a new WORK directory.')
        save(location,protocol)
        save(self.work/'split.json',self.splits)
        save(self.work/'environment.json',dict(python=__import__('sys').version, cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(), packages={name:importlib.metadata.version(name) for name in
                 ('torch','torchvision','numpy','scipy','scikit-image','scikit-learn','pandas','matplotlib')}))
        print('Unique pairs and split sizes:',len(rows),{k:len(v) for k,v in self.splits.items()},flush=True)

    def loader(self, split, epoch=0):
        training = split == 'segmentation_train'
        ds = Roads([(sid,self.rows[sid]) for sid in self.splits[split]],self.masks,training)
        return DataLoader(ds,batch_size=self.batch,shuffle=training,num_workers=self.workers,pin_memory=True,
                          generator=torch.Generator().manual_seed(self.seed+epoch))

    def train_segmentation(self):
        torch.manual_seed(self.seed)
        self.model = MambaUNet().to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(),lr=4e-4,weight_decay=.02)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=self.epochs,eta_min=2e-5)
        scaler = torch.amp.GradScaler('cuda')
        latest = self.work/'segmentation_progress.pt'
        start, best, best_model, history = 0, -1., None, []
        if latest.exists():
            state = torch.load(latest,weights_only=True,map_location='cpu')
            self.model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            schedule.load_state_dict(state['schedule'])
            scaler.load_state_dict(state['scaler'])
            start, best, best_model, history = state['epoch'], state['best'], state['best_model'], state['history']
            del state
        print(f'Mamba-UNet starts at epoch {start+1}/{self.epochs}; {sum(p.numel() for p in self.model.parameters()):,} parameters.',flush=True)
        for epoch in range(start,self.epochs):
            torch.manual_seed(self.seed+epoch)
            self.model.train()
            progress = tqdm(self.loader('segmentation_train',epoch),desc=f'Mamba train {epoch+1}/{self.epochs}',unit='batch')
            total_loss, steps = 0.,0
            for rgb, mask, junction in progress:
                self.resource_check()
                rgb = rgb.to(self.device,non_blocking=True).float()/255
                mask = mask.to(self.device,non_blocking=True).float()
                junction = junction.to(self.device,non_blocking=True).float()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda'):
                    road_logits,junction_logits = self.model(rgb)
                loss = training_loss(road_logits,junction_logits,mask,junction)
                if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite segmentation loss in epoch {epoch+1}.')
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.detach().item(); steps += 1
                if steps%20==0: progress.set_postfix(loss=f'{total_loss/steps:.4f}',lr=f'{schedule.get_last_lr()[0]:.1e}')
            self.model.eval()
            tp = union = 0
            with torch.inference_mode(), torch.autocast('cuda'):
                for rgb,mask,_ in tqdm(self.loader('validation'),desc=f'Mamba validation {epoch+1}',unit='batch'):
                    self.resource_check()
                    truth = mask.to(self.device)
                    logits,_ = self.model(rgb.to(self.device).float()/255)
                    pred = logits>=0
                    tp += int((pred&truth).sum()); union += int((pred|truth).sum())
            iou = tp/max(1,union)
            if iou>best:
                best, best_model = iou, {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
            history.append(dict(epoch=epoch+1,loss=total_loss/steps,validation_iou=iou))
            schedule.step()
            state = dict(epoch=epoch+1, model=self.model.state_dict(), optimizer=optimizer.state_dict(),
                         schedule=schedule.state_dict(),scaler=scaler.state_dict(), best=best,
                         best_model=best_model,history=history)
            data_file(latest,lambda stream: torch.save(state,stream))
            save(self.work/'segmentation_history.json',history)
            print(f'Epoch {epoch+1}/{self.epochs} | loss {total_loss/steps:.4f} | validation IoU {iou:.4f}',flush=True)
        self.model.load_state_dict(best_model,strict=True)
        self.model.requires_grad_(False).eval()
        data_file(self.work/'mamba_unet_trained_here.pt',lambda stream: torch.save(best_model,stream))

    @torch.inference_mode()
    def candidates(self, rgb):
        start = time.perf_counter()
        x = torch.from_numpy(rgb).permute(2,0,1).float()/255
        with torch.autocast('cuda'):
            logits,junction,levels = self.model(x[None].to(self.device),graph_features=True)
        probability = logits[0,0].float().sigmoid().cpu(); p = probability.numpy()
        base_seconds = time.perf_counter()-start
        seed = p>=.5
        settings = SimpleNamespace(pixel_threshold=.5,min_gap=3,max_gap=80,max_candidates=64,
            max_endpoints=64,candidate_neighbours=8,junction_neighbours=4,max_route_roi_pixels=25000,
            min_route_evidence=.08,max_low_evidence_fraction=.85)
        original = core.ROUTER.propose_candidates(p,settings,seed)
        paths = [row['path'] for row in original]
        geometry = [row['features'][:13] for row in original]
        extras, extra_geometry = core.junction_paths(p,seed,junction[0,0].float().sigmoid().cpu().numpy(),paths,settings)
        paths += extras; geometry += extra_geometry
        usable = [core.ROUTER._plausible({'features':features},settings) for features in geometry]
        extras, extra_geometry = core.expanded_paths(p,seed,paths)
        paths += extras; geometry += extra_geometry; usable += [True]*len(extras)
        positions = np.flatnonzero(usable)
        paths = [paths[i] for i in positions]
        tokens = None
        if paths:
            geo = np.asarray(geometry,np.float32)[positions]
            geo[:,[3,8,9]] /= [SIZE,32,32]
            geo[:,[6,7]] /= 4
            package = dict(paths=[torch.from_numpy(np.asarray(path,np.int32)) for path in paths],
                           geometry=torch.from_numpy(geo), seed=torch.from_numpy(seed), probability=probability,
                           target=torch.zeros(len(paths),dtype=torch.bool),precision=torch.zeros(len(paths)),
                           usable=torch.ones(len(paths),dtype=torch.bool))
            tokens = core.prepare_tokens(package,len(paths),x,[level.cpu().half() for level in levels])
        return seed, paths, tokens, base_seconds

    def inputs_for(self,sid):
        rgb = read_rgb(self.rows[sid])
        with np.load(self.masks/f'{sid}.npz',allow_pickle=False) as targets: truth = targets['mask']
        return rgb,truth

    def train_gnn(self):
        torch.manual_seed(self.seed+10_000)
        self.gnn = core.PathGraph((0,1,2)).to(self.device)
        latest = self.work/'gnn_progress.pt'
        optimizer = torch.optim.AdamW(self.gnn.parameters(),lr=5e-4,weight_decay=.02)
        start = 0
        history = []
        if latest.exists():
            state = torch.load(latest,weights_only=True,map_location='cpu')
            self.gnn.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            start, history = state['epoch'], state['history']
        if start < self.gnn_epochs:
            files = []
            total, positive = 0,0
            for sid in tqdm(self.splits['gnn_train'],desc='Build Path GNN training graphs',unit='tile'):
                self.resource_check()
                file = self.work/'gnn_tokens'/f'{sid}.pt'
                if not file.exists():
                    rgb,truth = self.inputs_for(sid)
                    seed,paths,tokens,_ = self.candidates(rgb)
                    if tokens is not None:
                        _,labels = counterfactuals(seed,truth,paths)
                        tokens['target'] = torch.from_numpy(labels)
                    counts = (len(paths),int(tokens['target'].sum()) if tokens is not None else 0)
                    data_file(file,lambda stream: torch.save(dict(tokens=tokens,counts=counts),stream))
                saved = torch.load(file,weights_only=True,map_location='cpu')
                found, accepted = saved['counts']
                if found: files.append(file)
                total += found; positive += accepted
            print(f'Training candidate edges {total:,}, positive {positive:,}.',flush=True)
            if positive == 0 or total == positive:
                print('The GNN training split contains only one edge class. The final policy will keep the baseline mask.',flush=True)
                save(self.work/'gnn_fallback.json',dict(reason='GNN requires both positive and negative edges',positive=positive,total=total))
                return
            weight = torch.tensor(min(15.,(total-positive)/positive),device=self.device)
            for epoch in range(start,self.gnn_epochs):
                torch.manual_seed(self.seed+10_000+epoch)
                self.gnn.train()
                order = np.random.default_rng(self.seed+epoch).permutation(len(files))
                progress = tqdm(order,desc=f'Path GNN train {epoch+1}/{self.gnn_epochs}',unit='tile')
                total_loss = 0.
                for i,index in enumerate(progress,1):
                    self.resource_check()
                    graph = torch.load(files[index],weights_only=True,map_location='cpu')['tokens']
                    graph = core.move_tokens(graph,self.device,self.gnn.scales)
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(self.gnn(graph),graph['target'].float(),pos_weight=weight)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.gnn.parameters(),1.)
                    optimizer.step()
                    total_loss += loss.detach().item()
                    if i%25==0: progress.set_postfix(loss=f'{total_loss/i:.4f}')
                history.append(dict(epoch=epoch+1,loss=total_loss/len(files)))
                state = dict(epoch=epoch+1,model=self.gnn.state_dict(),optimizer=optimizer.state_dict(),history=history)
                data_file(latest,lambda stream: torch.save(state,stream))
                save(self.work/'gnn_history.json',history)
                print(f'Path GNN epoch {epoch+1}/{self.gnn_epochs} | loss {history[-1]["loss"]:.4f}',flush=True)
        self.gnn.requires_grad_(False).eval()
        data_file(self.work/'path_gnn_trained_here.pt',lambda stream: torch.save(self.gnn.state_dict(),stream))

    @torch.inference_mode()
    def scored_tile(self,sid):
        file = self.work/'scored_tiles'/f'{sid}.npz'
        if file.exists():
            with np.load(file,allow_pickle=False) as record: return dict(record)
        rgb,_ = self.inputs_for(sid)
        started = time.perf_counter()
        if (self.work/'gnn_fallback.json').exists():
            x = torch.from_numpy(rgb).permute(2,0,1).to(self.device).float()/255
            with torch.autocast('cuda'):
                logits,_ = self.model(x[None])
            seed = (logits[0,0]>=0).cpu().numpy()
            paths,tokens,baseline_time = [],None,time.perf_counter()-started
        else:
            seed,paths,tokens,baseline_time = self.candidates(rgb)
        scores,features = np.empty(0,np.float32),np.empty((0,70),np.float32)
        if tokens is not None:
            scores = self.gnn(core.move_tokens(tokens,self.device,self.gnn.scales)).sigmoid().cpu().numpy()
            features = np.column_stack((core.edge_features(tokens,scores),core.safety_features(seed,paths))).astype(np.float32)
        flat,offsets = compact_routes(paths)
        record = dict(seed=seed,paths=flat,offsets=offsets,scores=scores,features=features,
                      baseline_seconds=np.asarray(baseline_time),c2_seconds=np.asarray(time.perf_counter()-started))
        save_npz(file,**record)
        return record

    def fit_c2(self):
        model_file = self.work/'c2_trained_here.joblib'
        if model_file.exists():
            self.utility = joblib.load(model_file)
            print('Loaded the utility models trained by this run.',flush=True)
            return
        tables = []
        for sid in tqdm(self.splits['c2_train'],desc='Measure counterfactual route outcomes (C1)',unit='tile'):
            self.resource_check()
            file = self.work/'c1'/f'{sid}.npz'
            if not file.exists():
                data = self.scored_tile(sid)
                _,truth = self.inputs_for(sid)
                outcomes,positives = counterfactuals(data['seed'],truth,unpack_routes(data))
                save_npz(file,x=data['features'],y=outcomes,scores=data['scores'],approved=positives)
            with np.load(file,allow_pickle=False) as record:
                if len(record['y']): tables.append(dict(record))
        labels = np.concatenate([table['y'] for table in tables]) if tables else np.empty((0,3))
        harm = int((labels[:,2]>0).sum())
        self.utility = None
        enough = min(harm,len(labels)-harm) >= 25
        summary = dict(routes=len(labels), harm=harm, restored_reference_pairs=int(labels[:,1].sum()),
                       fitted=enough, fallback=None if enough else 'Too few counterfactual examples in at least one harm class')
        if enough:
            x,scores,approved = (np.concatenate([table[name] for table in tables]) for name in ('x','scores','approved'))
            print(f'Training the four C2 predictors on {len(labels):,} isolated route outcomes.',flush=True)
            with threadpool_limits(limits=2): self.utility = core.train((x,labels,scores,approved,None),weighted=True)
        else:
            print('Insufficient C2 labels to learn a safe edit policy. Evaluation will keep the baseline mask.',flush=True)
        save(self.work/'c1_distribution.json',summary)
        data_file(model_file,lambda stream: joblib.dump(self.utility,stream))

    def rank(self,data):
        if self.utility is None or not len(data['scores']): return None
        with threadpool_limits(limits=2):
            predictions = core.predict(self.utility,data['features'])
        ranking,cost = core.ranked(data['scores'],predictions)
        return ranking,cost

    def choose(self,data,policy,ranks):
        if ranks is None: return ()
        return core.select(policy,data['scores'],*ranks)

    def calibrate(self):
        location = self.work/'calibration.json'
        if location.exists():
            self.policy = tuple(read(location)['policy'])
            print('Restored the validation-selected policy:',self.policy,flush=True)
            return
        totals = np.zeros((len(POLICIES),4),dtype=np.int64)
        for sid in tqdm(self.splits['validation'],desc='Calibrate full-mask policies',unit='tile'):
            self.resource_check()
            file = self.work/'calibration_tiles'/f'{sid}.npz'
            if not file.exists():
                data = self.scored_tile(sid)
                _,truth = self.inputs_for(sid)
                seed = data['seed']
                routes = [dict(wide=core.candidate_pixels(path)) for path in unpack_routes(data)]
                ranks = self.rank(data)
                reference = core.pair_labels(truth)
                before = core.joined(seed,reference)
                cache, rows = {},[]
                for policy in POLICIES:
                    chosen = self.choose(data,policy,ranks)
                    if chosen not in cache:
                        mask = core.render(seed,routes,chosen)
                        cache[chosen] = (int((mask&truth).sum()),int((mask|truth).sum()),*pair_counts(mask,reference,before))
                    rows.append(cache[chosen])
                save_npz(file,rows=np.asarray(rows,dtype=np.int64))
            with np.load(file,allow_pickle=False) as record: totals += record['rows']
        iou = totals[:,0]/np.maximum(1,totals[:,1])
        budget = self.risk_budget*len(self.splits['validation'])
        allowed = [i for i,row in enumerate(totals) if row[3]<=budget and iou[i]>=iou[-1]]
        best = max(allowed,key=lambda i:(totals[i,2],iou[i],-totals[i,3],i==len(POLICIES)-1))
        self.policy = POLICIES[best]
        save(location,dict(policy=self.policy,comparison=POLICIES,columns=['tp','union','restored','false_pairs'],
                           totals=totals.tolist(),validation_false_pair_budget=budget,selected_index=best))
        print('Locked validation policy:',self.policy,flush=True)

    def evaluate(self):
        for sid in tqdm(self.splits['test'],desc='Evaluate both models on all held-out tiles',unit='tile'):
            self.resource_check()
            file = self.work/'evaluation'/f'{sid}.json'
            if file.exists(): continue
            data = self.scored_tile(sid)
            rgb,truth = self.inputs_for(sid)
            seed = data['seed']
            start = time.perf_counter()
            paths = unpack_routes(data)
            ranks = None if self.policy[1]>1 else self.rank(data)
            chosen = self.choose(data,self.policy,ranks)
            corrected = core.render(seed,[dict(wide=core.candidate_pixels(path)) for path in paths],chosen)
            selection_seconds = time.perf_counter()-start
            reference = core.pair_labels(truth)
            before = core.joined(seed,reference)
            positive = reference[2]
            rows = []
            for i,mask in enumerate((seed,corrected)):
                row = image_metrics(mask,truth)
                restored, false_pairs = pair_counts(mask,reference,before)
                row.update(id=sid,model=MODELS[i],restored=restored,false_pairs=false_pairs,
                           missing=int((positive&~before).sum()),negatives=int((~positive&~before).sum()),
                           accepted=len(chosen) if i else 0,
                           seconds=float(data['c2_seconds'])+selection_seconds if i else float(data['baseline_seconds']))
                rows.append(row)
            if chosen:
                outcomes,_ = counterfactuals(seed,truth,[paths[i] for i in chosen])
                save(self.work/'selected_links'/f'{sid}.json',[
                    dict(candidate=int(i),gnn_score=float(data['scores'][i]),isolated_delta_iou=float(value[0]),
                         isolated_restored=int(value[1]),isolated_false_pairs=int(value[2]))
                    for i,value in zip(chosen,outcomes)])
            save_npz(self.work/'test_masks'/f'{sid}.npz',rgb=rgb,truth=truth,baseline=seed,c2=corrected)
            save(file,rows)

    def export(self, *, show_figures=True):
        import zipfile
        import matplotlib.pyplot as plt
        import pandas as pd
        out = self.work/'paper'
        out.mkdir(exist_ok=True)
        tiles = [read(self.work/'evaluation'/f'{sid}.json') for sid in self.splits['test']]
        left,right = map(list,zip(*tiles))
        frame = pd.DataFrame(left+right)
        frame.to_csv(out/'per_image_metrics.csv',index=False)
        save(out/'per_image_metrics.json',left+right)
        summaries = []
        for model, group in zip(MODELS,(left,right)):
            restored, missing, false_pairs, negatives, accepted = (
                sum(row[key] for row in group) for key in ('restored','missing','false_pairs','negatives','accepted'))
            summaries.append(dict(model=model,**aggregate(group), missing_reference_pairs=missing,
                                  restored_pairs=restored, restoration=restored/max(1,missing),
                                  additional_false_pairs=false_pairs,false_pairs_per_tile=false_pairs/len(group),
                                  false_pair_rate=false_pairs/max(1,negatives),accepted_links=accepted))
        summary = pd.DataFrame(summaries)
        summary.to_csv(out/'model_comparison.csv',index=False)
        save(out/'model_comparison.json',summaries)
        deltas = {key: summaries[1][key]-summaries[0][key] for key in summaries[0] if key!='model'}
        pd.DataFrame([deltas]).to_csv(out/'c2_minus_baseline.csv',index=False)
        intervals = paired_bootstrap_delta(left,right,seed=self.seed)
        save(out/'paired_tile_mean_differences_95ci.json',intervals)
        fig,axes = plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
        for ax,metric,title in zip(axes,('global_road_iou','global_dice_f1','mean_image_cldice'),('Pooled IoU','Pooled Dice','Mean clDice')):
            bars=ax.bar(['Mamba-UNet','+ C2'],summary[metric],color=['#356ea5','#c76d3a'])
            ax.bar_label(bars,fmt='%.3f',padding=3); ax.set(ylim=(0,1.1),title=title)
        for extension in ('png','pdf'): fig.savefig(out/f'comparison.{extension}',dpi=300)
        if show_figures: plt.show()
        plt.close(fig)
        calibration = read(self.work/'calibration.json')
        values = np.asarray(calibration['totals'])
        fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
        ax.scatter(values[:,3]/len(self.splits['validation']),values[:,2],label='Validation policies')
        selected = values[calibration['selected_index']]
        ax.scatter([selected[3]/len(self.splits['validation'])],[selected[2]],marker='x',s=90,label='Locked policy')
        ax.set(xlabel='Additional false reference pairs per tile',ylabel='Restored reference pairs'); ax.legend()
        for extension in ('png','pdf'): fig.savefig(out/f'validation_tradeoff.{extension}',dpi=300)
        if show_figures: plt.show()
        plt.close(fig)
        ranked = sorted(tiles,key=lambda tile:(tile[1]['iou']-tile[0]['iou'],tile[1]['id']))
        examples = dict.fromkeys(tile[0]['id'] for tile in [*ranked[:2],*ranked[-2:]])
        for sid in examples:
            with np.load(self.work/'test_masks'/f'{sid}.npz',allow_pickle=False) as saved:
                fig,axes = plt.subplots(1,5,figsize=(14,3),layout='constrained')
                masks = [saved[name] for name in ('rgb','truth','baseline','c2')]
                for ax,data,title in zip(axes,[*masks,masks[3]&~masks[2]],
                    ('Satellite','Reference','Mamba-UNet','Mamba-UNet + C2','Added road pixels')):
                    ax.imshow(data,cmap='gray' if data.ndim==2 else None,vmin=0,vmax=1 if data.ndim==2 else 255)
                    ax.set_title(title); ax.axis('off')
                fig.suptitle(f'Holdout tile {sid} (selected by IoU difference)')
                for extension in ('png','pdf'): fig.savefig(out/f'example_{sid}.{extension}',dpi=300)
                if show_figures: plt.show()
                plt.close(fig)
                for key in ('truth','baseline','c2'):
                    save(out/'example_graphs'/f'{sid}_{key}.json',core.ROUTER.skeleton_graph(saved[key]))
        for name in ('protocol.json','split.json','environment.json','segmentation_history.json',
                     'gnn_history.json','gnn_fallback.json','c1_distribution.json','calibration.json'):
            if (self.work/name).exists(): (out/name).write_bytes((self.work/name).read_bytes())
        notes = (
            '# DeepGlobe from-scratch evaluation\n\n'
            'All neural weights began from random initialization. Both arms used the same segmentation checkpoint selected by validation IoU. '
            'The second arm adds the Path GNN and C2 predictors trained on separate tile groups in this run. '\
            '\n\nThe validation-selected policy may retain the baseline mask. '
            'The test uses unique labeled tiles withheld from fitting and validation in this run. '
            'Split independence is tile-level. Geographic independence and independence from prior research on the public dataset are unverified. '\
            '\n\nConnectivity is measured using sampled raster-derived reference pairs. False-pair counts do not directly count physical junctions. '
            'The dataset does not supply reference vectors for official APLS or TOPO. Paired intervals resample tiles and describe differences in per-tile means. '
            'Example images show extremes of test IoU difference and should be interpreted as case studies.\n\n'
        )
        if self.max_tiles is not None:
            notes = 'SMOKE RUN · Limited tiles and epochs. The scores are diagnostic.\n\n'+notes
        (out/'REPORT.md').write_text(notes+'```text\n'+summary.to_string(index=False)+'\n```\n',encoding='utf-8')
        def build_zip(stream):
            with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as archive:
                for file in sorted(out.rglob('*')):
                    if file.is_file(): archive.write(file,file.relative_to(self.work).as_posix())
                for file in sorted((self.work/'selected_links').glob('*.json')):
                    archive.write(file,file.relative_to(self.work).as_posix())
        data_file(self.work/'C2_Paper_Results.zip',build_zip)
        return summary
