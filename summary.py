import pandas as pd
from pathlib import Path
data=[l.split() for p in ['log51.txt','known51.txt'] for l in Path(p).read_text(encoding='utf-8-sig').splitlines() if '[' not in l and l.strip()]
df=pd.DataFrame(data,columns='dataset seed model epoch validNDCG HR NDCG MRR'.split())
for c in df.columns[3:]: df[c]=pd.to_numeric(df[c])
assert len(df)==30 and not df.duplicated(['dataset','seed','model']).any()
df.to_csv('runs.csv',index=False)
g=df.groupby(['dataset','model']) 
out=g[['HR','NDCG','MRR']].mean()
out['SD']=g.NDCG.std()
out.to_csv('results.csv')
print(out)
