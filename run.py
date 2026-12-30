"""ReChorus models with a controlled next-item evaluation harness."""
import sys, zipfile, csv, copy
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import torch
from torch import nn
sys.path.insert(0,str(Path('rec51/src').resolve()))
from models.sequential.SASRec import SASRec
from models.sequential.GRU4Rec import GRU4Rec

torch.set_num_threads(4)
L,D=12,32
args=NS(device='cpu',model_path='',buffer=0,num_neg=4,dropout=.1,test_all=0,
        history_max=L,emb_size=D,num_layers=1,num_heads=2,hidden_size=D)

class TSAPE(SASRec):
    """Port of rongbo-qi/TSAPE_Rec tmesasrec.py with padding masks."""
    def __init__(self,args,corpus):
        super().__init__(args,corpus)
        self.rnn=nn.LSTM(1,D,3,batch_first=True)
        self.local=nn.Sequential(nn.Conv1d(D,D,3,padding=1),nn.GELU(),nn.Conv1d(D,D,5,padding=2))
        self.se=nn.Sequential(nn.Linear(D,D//16),nn.ReLU(),nn.Linear(D//16,D),nn.Sigmoid())
        self.map_t=nn.Sequential(nn.Linear(D,D),nn.ReLU(),nn.Linear(D,D),nn.ReLU(),nn.Linear(D,D),nn.LayerNorm(D))
        self.norm=nn.Sequential(nn.LayerNorm(D),nn.Dropout(.1))
        self.proj=nn.Linear(D,D)
        self.zero=False

    def forward(self,f):
        h=f['history_items']
        m=(h>0).unsqueeze(-1)
        # Each elapsed interval belongs to its earlier event. Last interval unknown.
        gap=f['gap']
        z=self.rnn((torch.zeros_like(gap) if self.zero else gap).unsqueeze(-1))[0]*m
        z=(z+self.local(z.transpose(1,2)).transpose(1,2))*m
        gate=self.se(z.sum(1)/m.sum(1))
        pos=(f['lengths'][:,None]-self.len_range[:h.size(1)])*m.squeeze(-1)
        x=self.norm(self.i_embeddings(h)+self.p_embeddings(pos))+self.map_t(z*gate[:,None])*m
        for layer in self.transformer_block:
            x=layer(x,torch.ones(1,1,h.size(1),h.size(1),dtype=torch.long).tril())
        v=self.proj(x[torch.arange(len(h)),f['lengths']-1])
        return {'prediction':(v[:,None]*self.i_embeddings(f['item_id'])).sum(-1)}

def prepare(name):
    if name=='ML1M':
        with zipfile.ZipFile('ml-1m.zip') as z:
            rows=[list(map(int,line.split(b'::'))) for line in z.open('ml-1m/ratings.dat')]
        assert len(rows)==1000209
        df=pd.DataFrame(rows,columns=['user_id','item_id','rating','time']).drop(columns='rating')
    else:
        root=Path('rec51/data/Grocery_and_Gourmet_Food')
        df=pd.concat([pd.read_csv(root/(s+'.csv'),sep='\t',usecols=['user_id','item_id','time']) for s in ('train','dev','test')])
    df=df.sort_values(['user_id','time'],kind='stable')
    df['item_id']=pd.factorize(df.item_id)[0]+1
    size=df.item_id.max()+1
    rng=np.random.default_rng(51)
    groups=df.groupby('user_id')
    users=groups.size()
    chosen=rng.choice(users[users>=5].index,1500,replace=False)
    parts=[[],[],[]]
    intervals=[]
    for u in chosen:
        a=groups.get_group(u)
        items=a.item_id.to_numpy()
        times=a.time.to_numpy()
        seen=set(items)
        for j in range(max(1,len(a)-12),len(a)):
            part=max(0,j-len(a)+3)
            hist=items[max(0,j-L):j]
            gap=np.diff(times[max(0,j-L):j])
            if part==2: intervals.extend(gap)
            neg=set()
            while len(neg)<(99 if part else 4):
                v=int(rng.integers(1,size))
                if v not in seen: neg.add(v)
            parts[part].append((np.pad(hist,(0,L-len(hist))),len(hist),
                np.pad(np.clip(gap/86400,0,1),(0,L-len(gap))),[items[j],*sorted(neg)]))
    print(name,size-1,[len(x) for x in parts],np.mean(np.array(intervals)==0),np.mean(np.array(intervals)>=86400),flush=True)
    keys=['history_items','lengths','gap','item_id']
    return NS(n_users=int(df.user_id.max()+1),n_items=int(size)),[
        {k:torch.tensor(np.array(x),dtype=torch.float if k=='gap' else torch.long) for k,x in zip(keys,zip(*p))} for p in parts]

def batches(data,order):
    for ix in order.split(256):
        yield dict(batch_size=len(ix),**{k:v[ix] for k,v in data.items()})

@torch.no_grad()
def evaluate(model,data):
    model.eval()
    scores=torch.cat([model(f)['prediction'] for f in batches(data,torch.arange(len(data['lengths'])))])
    assert torch.isfinite(scores).all()
    rank=1+(scores[:,1:]>=scores[:,:1]).sum(1)
    return [(rank<=10).float().mean().item(),((rank<=10)/torch.log2(rank+1)).mean().item(),(1/rank).mean().item()]

if __name__=='__main__':
    for name in ['Grocery','ML1M']:
        corpus,(train,val,test)=prepare(name)
        for seed in [51,52,53]:
            for label,cls in [('GRU4Rec',GRU4Rec),('SASRec',SASRec),('TSAPE',TSAPE),('ZeroGap',TSAPE)]:
                torch.manual_seed(seed)
                model=cls(args,corpus)
                model.zero=label=='ZeroGap'
                opt=torch.optim.Adam(model.parameters(),lr=.003)
                gen=torch.Generator().manual_seed(seed)
                best=-1
                for e in range(1,6):
                    model.train()
                    for f in batches(train,torch.randperm(len(train['lengths']),generator=gen)):
                        opt.zero_grad()
                        loss=model.loss(model(f))
                        loss.backward()
                        opt.step()
                    score=evaluate(model,val)[1]
                    if score>best:
                        best,epoch,state=score,e,copy.deepcopy(model.state_dict())
                model.load_state_dict(state)
                print(name,seed,label,epoch,best,*evaluate(model,test),flush=True)
