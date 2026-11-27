"""Import a registered Kaggle export, then rebuild with latexmk or Tectonic."""
import argparse
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ['Mamba-UNet', 'Path confidence', 'Counterfactual utility', 'Strict risk']
CITIES = ['AOI_2_Vegas','AOI_3_Paris','AOI_4_Shanghai','AOI_5_Khartoum']
FRACTIONS = ['global_road_iou','global_dice_f1','global_precision','global_recall','mean_image_cldice','restoration','APLS']
def read_export(folder):
    protocol=json.loads((folder/'protocol.json').read_text())
    dg=protocol['deepglobe_status']
    if dg not in ('DeepGlobe_new_tiles','DeepGlobe_development') or protocol['smoke'] or protocol['models']!=MODELS:
        raise ValueError('Unrecognized evaluation protocol')
    cohorts=[protocol['splits'][name] for name in ('train','validation','test')]
    identifiers=[sid for cohort in cohorts for sid in cohort]
    if any(not cohort for cohort in cohorts) or len(set(identifiers))!=len(identifiers):
        raise ValueError('Split manifest contains empty or overlapping cohorts')
    records={}
    with (folder/'comparison.csv').open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            ds,city,name=r['dataset'],r['city'],r['model']
            key=(ds,city,name)
            if ds not in (dg,'SpaceNet3') or name not in MODELS or city not in (['All']+CITIES if ds=='SpaceNet3' else ['All']) or key in records:
                raise ValueError(f'Unexpected or duplicate row {key}')
            for field in FRACTIONS+['restored','missing','false_pairs','mean_seconds','test_images']:
                raw=r[field]
                value=float(raw) if raw else None
                if value is not None and (not math.isfinite(value) or value<0 or (field in FRACTIONS and value>1)):
                    raise ValueError(f'Invalid {field} on {key}')
                r[field]=value
            for field in ('restored','missing','false_pairs','test_images'):
                if r[field] is None or not r[field].is_integer(): raise ValueError(field)
            if r['restored']>r['missing'] or (r['missing'] and (r['restoration'] is None or abs(r['restoration']-r['restored']/r['missing'])>1e-7)):
                raise ValueError('Inconsistent restoration denominator')
            if not r['missing'] and r['restoration'] is not None:
                raise ValueError('Undefined restoration requires an empty cell')
            if ds==dg and r['APLS'] is not None:
                raise ValueError('DeepGlobe has no registered reference graph')
            records[key]=r
    for ds,city,_ in list(records):
        group=[records[ds,city,m] for m in MODELS]
        if len({r['test_images'] for r in group})!=1: raise ValueError('Unpaired coverage')
    if records[dg,'All',MODELS[0]]['test_images']!=len(protocol['splits']['test']):
        raise ValueError('Incomplete DeepGlobe scoring')
    return dg,records

def table(file,label,caption,headers,rows):
    def display(value):
        if value == 'Path confidence':
            return 'Mamba-UNet + Path GNN'
        return 'TBD' if value is None else f'{value:.4f}' if isinstance(value,float) else str(value)

    def best(values, rank):
        measured = [float(display(v)) for v in values if v is not None]
        return rank(measured) if measured else None

    winners = {}
    if file != 'cities':
        higher = {'IoU','Dice','Precision','Recall','clDice','APLS','Restored','Fraction restored'}
        for j,header in enumerate(headers):
            if header in higher or header == 'Extra false pairs':
                rank = min if header == 'Extra false pairs' else max
                winners[j] = best([row[j] for row in rows],rank)

    out=[r'\begin{table*}[ht]\centering\small',r'\caption{'+caption+r'}\label{tab:'+label+'}',
         r'\begin{tabular}{l'+'r'*(len(headers)-1)+r'}\toprule',' & '.join(map(display,headers))+r'\\\midrule']
    for row in rows:
        row_winners = dict.fromkeys(range(1,len(row)),best(row[1:],max)) if file == 'cities' else winners
        cells = []
        for index,value in enumerate(row):
            cell = display(value)
            if value is not None and index in row_winners and float(cell) == row_winners[index]:
                cell = r'\textbf{'+cell+'}'
            cells.append(cell)
        out.append(' & '.join(cells)+r'\\')
    out.append(r'\bottomrule\end{tabular}\end{table*}')
    (ROOT/'tables').mkdir(exist_ok=True)
    (ROOT/'tables'/f'{file}.tex').write_text('\n'.join(out),encoding='utf8')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('export',type=Path,nargs='?')
    args=parser.parse_args()
    dg,records=read_export(args.export) if args.export else ('DeepGlobe',{})
    def rows(ds,fields,city='All'):
        return [[m]+[records.get((ds,city,m),{}).get(f) for f in fields] for m in MODELS[:3]]
    for file,lab,ds in [('deepglobe','dg',dg),('spacenet','sn','SpaceNet3')]:
        table(file,lab,ds.replace('_',' ')+' paired evaluation. Metrics are fractions. Time is seconds per tile.', ['Policy','IoU','Dice','Precision','Recall','clDice','Seconds'],rows(ds,FRACTIONS[:5]+['mean_seconds']))
    table('cities','cities','External geographic transfer. Entries are mean APLS for each policy.',['City']+MODELS[:3],[[city.split('_')[-1]]+[records.get(('SpaceNet3',city,m),{}).get('APLS') for m in MODELS[:3]] for city in CITIES])
    table('ablation','abl','Matched decision-rule ablation on SpaceNet. Candidate generation and rendering are shared by the confidence and utility arms.',['Policy','IoU','clDice','APLS'],rows('SpaceNet3',['global_road_iou','mean_image_cldice','APLS']))
    table('risk','risk','External connectivity recovery. Counts describe sampled reference pairs.',['Policy','Restored','Initially missing','Fraction restored','Extra false pairs'],rows('SpaceNet3',['restored','missing','restoration','false_pairs']))
    if args.export:
        if shutil.which('latexmk'): subprocess.run(['latexmk','-pdf','main.tex'],cwd=ROOT,check=True)
        elif shutil.which('tectonic'): subprocess.run(['tectonic','main.tex'],cwd=ROOT,check=True)
        else: print('Tables updated. Compile main.tex in Overleaf.')
if __name__=='__main__': main()
