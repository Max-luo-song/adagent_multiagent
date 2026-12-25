"""Optional DDPM clean-prediction constraints. Keep released model files unchanged."""
import json
import time
import numpy as np
from run_repro_demo import model_state_dict
from baseline import OUT, REF, CKPT, SEEDS, SIZE, causal, torch, file_sha256, Path

T=OUT.parent/'v3'


def channel_clip(x,observed):
    # Position and velocity have different physical scales. Vehicle dimensions are observed.
    v=x[...,4:6]
    speed=torch.linalg.vector_norm(v,dim=-1,keepdim=True)
    return torch.cat([x[...,:2].clamp(-1.5,1.5),x[...,2:4].clamp(-1,1),
                      v/(speed/(35/4)).clamp_min(1),
                      observed[:,:,4:5,6:8].expand_as(x[...,6:8])],dim=-1)


def centered(x,observed):
    # Symmetric smoothing leaves constant-speed tracks intact, including both boundaries.
    z=torch.cat((observed[:,:,4:5,:2],x[:,:,5:,:2]),2)
    y=x.clone()
    y[:,:,5:-1,:2]=(z[:,:,:-2]+2*z[:,:,1:-1]+z[:,:,2:])*.25
    return y


def hook(mode):
    def refine(x,alpha,var,ctx):
        obs=ctx['scene_tensor']
        if mode in ('channel','combined'):
            x=channel_clip(x,obs)
        if mode in ('center','combined'):
            x=centered(x,obs)
        return torch.where(ctx['keep_mask'],obs,x)
    return refine


def run():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from nuplan_extent.planning.training.preprocessing.features.scene_tensor import SceneTensor
    meta=json.loads((OUT/'manifest.json').read_text())
    assert meta['checkpoint']==file_sha256(CKPT) and meta['config']==file_sha256(REF/'config.yaml')
    assert SEEDS==meta['seeds'] and SIZE==meta['batch']
    starts=sorted({e['uid']//SIZE*SIZE for e in json.loads((OUT/'edges.json').read_text())})
    cfg=OmegaConf.load(REF/'config.yaml')
    model=instantiate(cfg.model)
    model.load_state_dict(model_state_dict(torch.load(CKPT,map_location='cpu',weights_only=False)),strict=True)
    model.cuda().eval().requires_grad_(False)
    model.diffuser.constrain_mode=['map']
    model.diffuser.constraint_gamma=[1.]
    T.mkdir(exist_ok=True,parents=True)
    spec=dict(checkpoint=meta['checkpoint'],config=meta['config'],seeds=SEEDS,starts=starts,
              runner=file_sha256(Path(__file__)),modes=['combined','channel','center'])
    manifest=T/'sampler.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==spec
    manifest.write_text(json.dumps(spec,indent=2))
    print('ready',len(starts))
    def draw(mode,seed):
        model.diffuser.anchor_refiner=hook(mode) if mode else None
        torch.manual_seed(seed)
        f=SceneTensor(**{k:torch.stack([a[k] for a in items]).cuda() for k in items[0]})
        keep=torch.zeros_like(f.tensor)
        keep[:,:,:5]=1
        y,_=model.diffuser.sample(scene_tensor=f.tensor,valid_mask=f.validity,
            global_context=model.global_encoder(f),keep_mask=keep,raw_map=model.extract_raw_map(f))
        assert y.isfinite().all()
        return y[:,:,5:].detach().cpu().numpy()
    begin=time.time()
    replay={}
    for j in starts:
        items=[]
        for s in meta['samples'][j:j+SIZE]:
            path=Path(s['raw'])
            assert file_sha256(path)==s['raw_hash']
            f,ids=causal(torch.load(path,map_location='cpu',weights_only=False))
            assert ids==s['slots']
            items.append(f)
        if j==starts[0]:
            replay['map']=float(np.abs(draw(None,0)-np.load(OUT/'map'/f'pred_{j:03d}.npy')[:,0]).max())
            print(replay)
            assert replay['map']<1e-5
        for mode in spec['modes']:
            dst=T/mode/f'pred_{j:03d}.npy'
            dst.parent.mkdir(exist_ok=True)
            if not dst.exists():
                y=np.stack([draw(mode,seed) for seed in SEEDS],1)
                tmp=dst.with_suffix('.tmp.npy')
                np.save(tmp,y)
                tmp.replace(dst)
            if j==starts[-1]:
                replay[mode]=float(np.abs(np.load(dst)[:,0]-draw(mode,0)).max())
                assert replay[mode]<1e-5
        print(j,round(time.time()-begin,1))
    (T/'replay.json').write_text(json.dumps(replay))

if __name__=='__main__':
    run()
