"""Windows course pipeline. Run train first, then evaluate once choices are frozen."""
import argparse, csv, json, random, hashlib, platform
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataset import BrainSegmentationDataset as Dataset
from transform import transforms
from unet import UNet
from loss import DiceLoss


def write_csv(path, rows):
    with open(str(path), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def metrics(c):
    tp, fp, fn = c
    return dict(dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
                iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                precision=tp/(tp+fp) if tp+fp else float('nan'),
                recall=tp/(tp+fn) if tp+fn else float('nan'))


def evaluate(model, loader, device, criterion, figure_dir=None):
    counts = np.zeros((len(loader.dataset.patients), 3), dtype=np.int64)
    baseline = counts.copy(); total = 0.; offset = 0; shown = set()
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            prob = model(x); total += criterion(prob, y).item()*len(x)
            pred = prob.cpu().numpy() > .5; truth = y.cpu().numpy() > .5
            for j in range(len(x)):
                pi, si = loader.dataset.patient_slice_index[offset+j]
                p, t = pred[j,0], truth[j,0]
                counts[pi] += [np.logical_and(p,t).sum(), np.logical_and(p,~t).sum(), np.logical_and(~p,t).sum()]
                baseline[pi,2] += t.sum()
                # First labeled slice per patient, fixed independently of predictions.
                if figure_dir and pi not in shown and t.any():
                    shown.add(pi); fig, ax = plt.subplots(1,3,figsize=(9,3))
                    img=x[j,1].cpu().numpy()
                    for a in ax:a.imshow(img,cmap='gray');a.axis('off')
                    ax[1].imshow(np.ma.masked_where(~t,t),cmap='Greens',alpha=.45,vmin=0,vmax=1)
                    ax[2].imshow(np.ma.masked_where(~p,p),cmap='Reds',alpha=.45,vmin=0,vmax=1)
                    for a,title in zip(ax,['MRI','Reference','Prediction']):a.set_title(title)
                    fig.suptitle(loader.dataset.patients[pi]+' | processed slice '+str(si))
                    fig.tight_layout();fig.savefig(str(figure_dir/(loader.dataset.patients[pi]+'.png')),dpi=150);plt.close(fig)
            offset += len(x)
    rows = [dict(patient=pid, **metrics(c)) for pid,c in zip(loader.dataset.patients,counts)]
    return total/len(loader.dataset), rows, baseline


def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['train','evaluate'])
    ap.add_argument('--images',default='./kaggle_3m');ap.add_argument('--out',default='./outputs/course_final')
    ap.add_argument('--epochs',type=int,default=30);ap.add_argument('--patience',type=int,default=7)
    ap.add_argument('--batch-size',type=int,default=2);ap.add_argument('--lr',type=float,default=1e-4)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');print('Device:',device)
    model=UNet().to(device);criterion=DiceLoss();split=Path(__file__).with_name('splits.json')
    digest=hashlib.sha256(split.read_bytes()).hexdigest();best_path=out/'best.pt'
    if a.mode=='train':
        if best_path.exists():raise RuntimeError('Output already contains training. Choose a new --out folder.')
        train=Dataset(a.images,subset='train',transform=transforms(scale=.05,angle=15,flip_prob=.5))
        valid=Dataset(a.images,subset='validation',random_sampling=False)
        tl=DataLoader(train,batch_size=a.batch_size,num_workers=0,shuffle=True)
        vl=DataLoader(valid,batch_size=a.batch_size,num_workers=0,shuffle=False)
        optimizer=torch.optim.Adam(model.parameters(),lr=a.lr);best=-1.;stale=0;history=[]
        config=dict(vars(a),seed=42,threshold=.5,split_sha256=digest,python=platform.python_version(),torch=torch.__version__)
        (out/'config.json').write_text(json.dumps(config,indent=2))
        for epoch in range(1,a.epochs+1):
            model.train();loss_sum=0.
            for x,y in tl:
                x,y=x.to(device),y.to(device);optimizer.zero_grad();loss=criterion(model(x),y)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                loss.backward();optimizer.step();loss_sum+=loss.item()*len(x)
            val_loss,rows,_=evaluate(model,vl,device,criterion)
            score=float(np.mean([r['dice'] for r in rows]))
            history.append(dict(epoch=epoch,train_loss=loss_sum/len(train),val_loss=val_loss,val_dice=score))
            write_csv(out/'history.csv',history)
            print('Epoch {} | train {:.4f} | val loss {:.4f} | val Dice {:.4f}'.format(epoch,history[-1]['train_loss'],val_loss,score),flush=True)
            if score>best:
                best=score;stale=0;torch.save(model.state_dict(),str(best_path));write_csv(out/'best_validation.csv',rows)
                (out/'best_epoch.json').write_text(json.dumps(dict(epoch=epoch,val_dice=best)))
            else:stale+=1
            if stale>=a.patience:print('Early stopping');break
        fig,ax=plt.subplots(1,2,figsize=(9,3));e=[r['epoch'] for r in history]
        for k in ['train_loss','val_loss']:ax[0].plot(e,[r[k] for r in history],label=k)
        ax[0].legend();ax[0].set_ylabel('Dice loss');ax[1].plot(e,[r['val_dice'] for r in history]);ax[1].set_ylabel('Validation patient mean Dice')
        for x in ax:x.set_xlabel('Epoch')
        fig.tight_layout();fig.savefig(str(out/'learning_curves.png'),dpi=180);plt.close(fig)
        print('Best validation Dice:',best)
    else:
        if (out/'test_metrics.csv').exists():raise RuntimeError('Test already evaluated. Use saved results; do not tune on test.')
        config=json.loads((out/'config.json').read_text())
        if config['split_sha256']!=digest:raise RuntimeError('Split changed since training')
        model.load_state_dict(torch.load(str(best_path),map_location=device,weights_only=True))
        test=Dataset(a.images,subset='test',random_sampling=False)
        loader=DataLoader(test,batch_size=a.batch_size,shuffle=False,num_workers=0)
        figs=out/'test_overlays';figs.mkdir(exist_ok=True)
        _,rows,base=evaluate(model,loader,device,criterion,figs);write_csv(out/'test_metrics.csv',rows)
        write_csv(out/'empty_mask_baseline.csv',[dict(patient=p,**metrics(c)) for p,c in zip(test.patients,base)])
        rng=np.random.RandomState(42);idx=rng.randint(0,len(rows),size=(5000,len(rows)));summary={}
        for k in ['dice','iou','precision','recall']:
            v=np.array([r[k] for r in rows]);boot=np.nanmean(v[idx],axis=1)
            summary[k]=dict(mean=float(np.nanmean(v)),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist(),n_defined=int(np.isfinite(v).sum()))
        (out/'test_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
        write_csv(out/'failure_review.csv',sorted(rows,key=lambda r:r['dice']))

if __name__=='__main__':main()
