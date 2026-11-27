"""Explicit pixel and centerline metrics; no batch-average mislabeling."""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def image_metrics(prediction,truth):
    prediction,truth=np.asarray(prediction,bool),np.asarray(truth,bool)
    if prediction.shape!=truth.shape or truth.ndim!=2: raise ValueError('Metric mask shape mismatch')
    tp=int((prediction&truth).sum());fp=int((prediction&~truth).sum())
    fn=int((~prediction&truth).sum());tn=int((~prediction&~truth).sum())
    union=tp+fp+fn
    iou=tp/union if union else 1.
    dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.
    precision=tp/(tp+fp) if tp+fp else float(not truth.any())
    recall=tp/(tp+fn) if tp+fn else float(not prediction.any())
    sp,st=skeletonize(prediction),skeletonize(truth)
    if not sp.any() and not st.any(): cldice=1.
    elif not sp.any() or not st.any(): cldice=0.
    else:
        top_precision=float((sp&truth).sum())/sp.sum()
        top_recall=float((st&prediction).sum())/st.sum()
        cldice=2*top_precision*top_recall/(top_precision+top_recall) if top_precision+top_recall else 0.
    components_pred=ndi.label(prediction,np.ones((3,3)))[1]
    components_gt=ndi.label(truth,np.ones((3,3)))[1]
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,iou=iou,dice=dice,precision=precision,recall=recall,
                cldice=float(cldice),components_pred=int(components_pred),components_gt=int(components_gt),
                component_error=abs(int(components_pred)-int(components_gt)))


def aggregate(rows):
    if not rows: raise ValueError('No measured test rows')
    tp,fp,fn,tn=[sum(r[k] for r in rows) for k in ('tp','fp','fn','tn')]
    return dict(test_images=len(rows),global_road_iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,
                global_dice_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.,
                global_precision=tp/(tp+fp) if tp+fp else float(fn==0),
                global_recall=tp/(tp+fn) if tp+fn else float(fp==0),
                global_accuracy=(tp+tn)/(tp+tn+fp+fn),
                mean_image_iou=float(np.mean([r['iou'] for r in rows])),
                mean_image_cldice=float(np.mean([r['cldice'] for r in rows])),
                mean_component_error=float(np.mean([r['component_error'] for r in rows])),
                mean_seconds=float(np.mean([r.get('seconds',0.) for r in rows])))


def paired_bootstrap_delta(base_rows,corrected_rows,seed=42,repeats=1000):
    a={r['id']:r for r in base_rows};b={r['id']:r for r in corrected_rows}
    if set(a)!=set(b): raise ValueError('Paired bootstrap requires the same test image IDs')
    keys=sorted(a);n=len(keys);rng=np.random.default_rng(seed)
    result={}
    for metric in ('iou','cldice'):
        delta=np.array([b[k][metric]-a[k][metric] for k in keys])
        means=[float(delta[rng.integers(0,n,n)].mean()) for _ in range(repeats)]
        lo,hi=np.quantile(means,[.025,.975])
        result[metric]=dict(mean_delta=float(delta.mean()),ci95_low=float(lo),ci95_high=float(hi))
    return result
