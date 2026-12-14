"""Sung TRAIN copies + train-side music (VAR ~N(3,2.5) dB, 15 % a cappella) -> sep3 separator -> data/cache/psingsep_k{k}.
Matches the eval pipeline for sung files (separated vocals). Train-side music only; MusicNet test bank stays held out."""
import sys, random, numpy as np, pandas as pd, torch
from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/"src")); sys.path.insert(0,str(R/"scripts"))
from add26.data.bank import Bank
from train_sep import SepUNet, separate
torch.backends.cudnn.benchmark=False
net=SepUNet().cuda().eval(); net.load_state_dict(torch.load(R/"experiments/sep/sep3.pt",map_location="cuda")["model"])
mn=Bank(R/"data/cache/ext_music_mn"); nv=Bank(R/"data/cache/ext_noise_v2"); km=pd.read_csv(R/"data/cache/ext_noise_v2_meta.csv").kind.values
MUS=[(mn,i) for i in range(len(mn))]+[(nv,i) for i in np.flatnonzero(km=="music")]
for k in range(3):
    src=R/f"data/cache/psing_k{k}"
    if not Path(f"{src}.csv").exists(): continue
    b=Bank(src); keys=[x for x in b.index.key if "_train_" in x]; rng=random.Random(k); outs=[]
    with torch.no_grad():
        for j,key in enumerate(keys):
            v=b.get_key(key).astype(np.float32)
            if rng.random()>0.15:
                bk,i=rng.choice(MUS); mm=bk.get(i).astype(np.float32); mm=np.tile(mm,len(v)//max(len(mm),1)+1); s=rng.randrange(len(mm)-len(v)+1); mm=mm[s:s+len(v)]
                v=v+mm*(np.sqrt((v**2).mean())/(np.sqrt((mm**2).mean())+1e-9)/10**(rng.gauss(3,2.5)/20))
            pk=np.abs(v).max(); v=v*(0.99/pk) if pk>0.99 else v
            x=torch.from_numpy(v).cuda()[None]; n=x.shape[-1]; pad=(-n)%16000+512
            yy=separate(net,torch.nn.functional.pad(x,(0,pad)))[0,:n].clamp(-1,1).mul(32767).round().short().cpu().numpy(); outs.append(yy)
            if j%500==0: torch.cuda.empty_cache(); print(k,j,len(keys),flush=True)
    L=np.array([len(o) for o in outs]); np.save(R/f"data/cache/psingsep_k{k}.npy",np.concatenate(outs))
    pd.DataFrame({"key":keys,"offset":np.r_[0,np.cumsum(L)[:-1]],"length":L}).to_csv(R/f"data/cache/psingsep_k{k}.csv",index=False); print("wrote",k,len(keys),flush=True)
