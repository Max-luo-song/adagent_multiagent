"""Cache paired nuPlan inputs and sample the frozen Nexus behavior branch."""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from run_repro_demo import model_state_dict, file_sha256, CHECKPOINT_SHA256

ROOT = Path("artifacts/nuplan_evaluation")
REF = ROOT / "multicity128_official_v2"
OUT = Path(os.environ.get("IG_OUT", "artifacts/nexus_interaction/v1"))
SEEDS = list(range(8))
SIZE = 8
CKPT = Path("../checkpoints/nuplan.ckpt")


def causal(raw):
    v = raw['validity'][:, :5].bool().all(1)
    x = raw['tensor'][:, :5, :8]
    ids = sorted(torch.where(v)[0].tolist(), key=lambda i: (
        i != 0, float(x[i,4,:2].norm()), *x[i,4,:4].tolist()))[:64]
    assert ids[0] == 0
    t = torch.zeros(64,21,8)
    t[:len(ids), :5] = x[ids]
    # Backward differences in normalized coordinates (104 m / 4 m/s / 0.5 s).
    t[:len(ids),1:5,4:6] = torch.diff(t[:len(ids),:5,:2],dim=1)*52
    mask = torch.zeros(64,21)
    mask[:len(ids)] = 1
    g = raw['road_graph']
    gv = raw['road_graph_validity'] * (g[...,2:4].sum(-1,keepdim=True)==1)
    return dict(tensor=t, validity=mask, road_graph=g, road_graph_validity=gv), ids


def prepare():
    previous = OUT/'manifest.json'
    if previous.exists():
        assert json.loads(previous.read_text())['runner']==file_sha256(Path(__file__)), 'Choose a new IG_OUT'
    samples = []
    for root in [REF, ROOT/'independent256_v1']:
        for s in json.loads((root/'run.json').read_text())['scenarios']:
            p = root/'raw_features'/f"{s['index']:03d}_{s['token']}.pt"
            samples.append(dict(s,raw=str(p), uid=len(samples)))
    assert len(set(s['token'] for s in samples)) == len(samples) == 384
    for city in sorted(set(s['city'] for s in samples)):
        rows = [s for s in samples if s['city']==city]
        trips = sorted(set(s['trip'] for s in rows))
        for s in rows:
            i = trips.index(s['trip']) % 4
            s['split'] = ['train','train','val','test'][i]
    assert len(set((s['trip'],s['split']) for s in samples)) == len(set(s['trip'] for s in samples))
    pairs = []
    for s in samples:
        raw = torch.load(s['raw'],map_location='cpu',weights_only=False)
        f, ids = causal(raw)
        altered = {k:v.clone() for k,v in raw.items()}
        altered['tensor'][:,5:] = 17
        altered['validity'][:,5:] = 1-raw['validity'][:,5:]
        alt, other = causal(altered)
        assert ids == other and all(torch.equal(f[k],alt[k]) for k in f)
        pairs.append(f)
        s['slots'] = ids
        s['raw_hash'] = file_sha256(Path(s['raw']))
        np.savez(OUT/f"{s['uid']:03d}.npz", truth=raw['tensor'][ids].numpy(),
                 ok=raw['validity'][ids].numpy(), history=f['tensor'][:len(ids),:5].numpy(),
                 road=f['road_graph'].numpy(), valid=f['road_graph_validity'].numpy())
    assert file_sha256(CKPT)==CHECKPOINT_SHA256
    spec=dict(samples=samples,seeds=SEEDS,batch=SIZE,checkpoint=CHECKPOINT_SHA256,
              config=file_sha256(REF/'config.yaml'),runner=file_sha256(Path(__file__)),
              torch=torch.__version__,cuda=torch.version.cuda)
    path=OUT/'manifest.json'
    if path.exists():
        assert json.loads(path.read_text())==spec, 'Use a fresh IG_OUT for changed inputs'
    path.write_text(json.dumps(spec,indent=2))
    print('inputs ready',len(samples))
    return pairs,alt


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    control=os.environ.get('IG_MODE','default')
    assert control in ('default','map','map_sma','map_clip')
    if control!='default':
        spec=json.loads((OUT/'manifest.json').read_text())
        assert spec['checkpoint']==file_sha256(CKPT) and spec['config']==file_sha256(REF/'config.yaml')
        features=[]
        for row in spec['samples']:
            assert file_sha256(Path(row['raw']))==row['raw_hash']
            f,slots=causal(torch.load(row['raw'],map_location='cpu',weights_only=False))
            assert slots==row['slots']
            features.append(f)
        probe=features[-1]
    else:
        features,probe = prepare()
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from nuplan_extent.planning.training.preprocessing.features.scene_tensor import SceneTensor
    cfg=OmegaConf.load(REF/'config.yaml')
    assert cfg.model.diffuser.steps==32 and list(cfg.model.diffuser.constrain_mode)==['map','sma','clip']
    model=instantiate(cfg.model)
    model.load_state_dict(model_state_dict(torch.load(CKPT,map_location='cpu',weights_only=False)), strict=True)
    model.cuda().eval().requires_grad_(False)
    print('loaded',torch.cuda.get_device_name(0))
    def draw(items,seed):
        torch.manual_seed(seed)
        f=SceneTensor(**{k:torch.stack([d[k] for d in items]).cuda() for k in items[0]})
        keep=torch.zeros_like(f.tensor)
        keep[:,:,:5]=1
        result,_=model.diffuser.sample(scene_tensor=f.tensor,valid_mask=f.validity,
            global_context=model.global_encoder(f),keep_mask=keep,raw_map=model.extract_raw_map(f))
        assert result.isfinite().all()
        return result[:,:,5:].detach().cpu().numpy()

    dest=OUT
    if control!='default':
        model.diffuser.constrain_mode=control.split('_')
        model.diffuser.constraint_gamma=[1.]*len(model.diffuser.constrain_mode)
        dest=OUT/control
        dest.mkdir(exist_ok=True)
        (dest/'control.json').write_text(json.dumps(dict(mode=control,runner=file_sha256(Path(__file__)))))
    start=time.time()
    for j in range(0,len(features),SIZE):
        path=dest/f'pred_{j:03d}.npy'
        if path.exists():
            continue
        items=features[j:j+SIZE]
        pred=np.stack([draw(items,seed) for seed in SEEDS],axis=1)
        if j==len(features)-SIZE:
            delta=float(np.max(np.abs(pred[:,0]-draw(items[:-1]+[probe],0))))
            (dest/'replay.json').write_text(json.dumps(dict(max_abs=delta,seed=0,batch=j)))
            assert delta < 1e-5
        tmp=path.with_suffix('.tmp.npy')
        np.save(tmp,pred)
        tmp.replace(path)
        print(j,pred.shape,round(time.time()-start,2))

if __name__=='__main__':
    main()
