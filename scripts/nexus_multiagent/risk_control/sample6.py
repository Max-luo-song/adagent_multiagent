from lab6 import *
from scenes import load_model
from generate import draw


if __name__=='__main__':
    model=load_model()
    rows=[]
    for i in range(len(NEW)):
        frames,roads=setup(i)
        for seed in SEEDS:
            rows.append(dict(layout=i,seed=seed,base=draw(model,frames,roads,seed)))
            print(i,seed,flush=True)
    save('natural',rows)
    from infer6 import run
    run(model,rows)
