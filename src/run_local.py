"""Run the full from-scratch DeepGlobe study locally or check it with a smoke run."""
import argparse
from pathlib import Path
import shutil
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='DeepGlobe folder containing satellite images and masks')
    parser.add_argument('--output', type=Path, required=True, help='Directory for checkpoints and results')
    parser.add_argument('--smoke', action='store_true', help='Limit the run to the selected smoke cohort')
    parser.add_argument('--smoke-tiles', type=int, default=160, help='Labeled tiles sampled for smoke mode')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--graph-epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0, help='Windows default is zero worker subprocesses')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gpu-fraction', type=float, default=.70, help='Fraction of dedicated GPU RAM available to PyTorch')
    args = parser.parse_args()
    if not 0 < args.gpu_fraction <= 1:
        parser.error('--gpu-fraction must be greater than 0 and at most 1')
    if not args.data.is_dir():
        parser.error(f'DeepGlobe folder not found: {args.data}')
    data, output = args.data.resolve(), args.output.resolve()
    if output == data or data in output.parents:
        parser.error('--output must be outside the source images folder')
    output.mkdir(parents=True, exist_ok=True)
    import psutil
    import torch
    import matplotlib
    matplotlib.use('Agg')
    from c2_scratch_study.scratch_pipeline import Study

    if not torch.cuda.is_available():
        parser.error('PyTorch cannot access an NVIDIA GPU. Use the CUDA-enabled local Python environment.')
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)

    def check_resources():
        if psutil.virtual_memory().available < 1024**3:
            raise MemoryError('Available system RAM fell below 1 GiB. The last completed epoch can be resumed.')
        if shutil.disk_usage(output).free < 2*1024**3:
            raise OSError('Less than 2 GiB remains on the output drive. The last completed epoch can be resumed.')

    check_resources()
    print('SMOKE' if args.smoke else 'FULL', '|', torch.cuda.get_device_name(), '| PyTorch', torch.__version__, flush=True)
    print('Available system RAM GiB:', round(psutil.virtual_memory().available/1024**3, 2), flush=True)
    print('Output directory:',output,flush=True)
    epochs = args.epochs if args.epochs is not None else (12 if args.smoke else 24)
    gnn_epochs = args.graph_epochs if args.graph_epochs is not None else (1 if args.smoke else 10)
    study = Study(data,output,args.seed,epochs,gnn_epochs,args.batch_size,args.workers,.10,
                  max_tiles=args.smoke_tiles if args.smoke else None,resource_check=check_resources)
    phases = [('Prepare',study.prepare),('Mamba-UNet',study.train_segmentation),('Path GNN',study.train_gnn),
              ('C1 and C2',study.fit_c2),('Validation policy',study.calibrate),('Held-out evaluation',study.evaluate)]
    for label,run in phases:
        check_resources()
        start=time.monotonic()
        print(f'Starting {label}',flush=True)
        run()
        print(f'Finished {label} in {time.monotonic()-start:.1f}s | CUDA peak reserved '
              f'{torch.cuda.max_memory_reserved()/1024**3:.2f} GiB',flush=True)
    print(study.export(show_figures=False).to_string(index=False),flush=True)
    print('Results ZIP:',output/'C2_Paper_Results.zip',flush=True)


if __name__ == '__main__':
    main()
