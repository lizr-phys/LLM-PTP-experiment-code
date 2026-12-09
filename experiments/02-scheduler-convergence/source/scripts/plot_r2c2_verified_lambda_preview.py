#!/usr/bin/env python3
"""Compact view of a completed actual control; contains no fabricated grid points."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src')]
from paise.r2c2_grid import sha,dump,write_csv
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=ROOT/'results/r2c2-stability-pilot-20261029';source=p/'derived/stability-theory-comparison.csv';out=p/'derived'
report=json.loads((p/'derived/analysis.json').read_text())
if report['status']!='passed' or report['actual_processes']!=1 or report['operator_endpoints']!=42:raise ValueError('Control not qualified')
with source.open() as f:rows=list(csv.DictReader(f))
if len(rows)!=42 or any(r['censored']=='True' for r in rows):raise ValueError('Unexpected pilot coverage')
dump(out/'verified-lambda-contract.json',dict(conclusion='In this B4/C128 fixed-PIM control all21 lambda confirmations match the ideal model',
 source=str(source),source_sha256=sha(source),actual_physical_processes=1,paired_operator_states=42,
 intended_use='Completed-geometry preview; no claim about uncompleted larger geometries',
 smoothing='PCHIP visual guide only; original21 sampled states retained',epsilon=.01,hold=8,window=8))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
fig,ax=plt.subplots(figsize=(6.3,3.9),layout='constrained')
for op,marker,color in [('AS','o','#3F6D9A'),('AV','x','#B66045')]:
 r=sorted([x for x in rows if x['operator']==op],key=lambda x:float(x['lambda_value']))
 x=np.array([float(t['lambda_value']) for t in r]);y=np.array([int(t['actual_confirmed_update']) for t in r]);theory=np.array([int(t['ideal_confirmed_update']) for t in r])
 if len(r)!=21 or not np.array_equal(y,theory):raise ValueError('Does not support the stated verified conclusion')
 if op=='AS':
  xx=np.linspace(.7,.9,300);ax.plot(xx,PchipInterpolator(x,y)(xx),color=color,lw=1.2,label='PCHIP visual guide')
  ax.plot(x,theory,'--',color='.45',lw=.9,label='Ideal theory')
  ax.plot(x,y,marker,ls='none',mfc='white',mec=color,ms=5,mew=.9,label='AS actual')
 else:ax.plot(x,y,marker,ls='none',color=color,ms=3.5,mew=.9,label='AV actual')
ax.set(xlabel='Lambda',ylabel='Confirmed EMA updates',xticks=[.7,.8,.9],xlim=(.695,.905),ylim=(17,55),yticks=[20,28,40,51])
right=ax.secondary_yaxis('right',functions=(lambda x:x+7,lambda x:x-7));right.set_ylabel('Completed PIM observations');right.set_yticks([27,35,58])
ax.legend(loc='upper left',fontsize=7.5)
fig.suptitle('Verified fixed-PIM control: batch4, context128\n21 lambda values; controlled initial prediction bias -99%',fontsize=10)
exports=[]
for ext in ['png','svg','pdf']:
 f=out/('verified-lambda-preview.'+ext);fig.savefig(f,dpi=300);exports.append(dict(path=f.name,sha256=sha(f),bytes=f.stat().st_size))
plt.close(fig);dump(out/'figure-exports-verified-lambda.json',exports)
print(json.dumps(dict(status='passed',source_sha256=sha(source),exports=exports),indent=2))
