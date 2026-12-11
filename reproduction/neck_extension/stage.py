"""Stage the archived scripts on the original server; never overwrite an existing run."""
from pathlib import Path
import argparse,shutil
HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--runs',nargs='+',choices=['NeckExtension36','NeckPnP37','NeckBPnP38','NeckUNet39'],required=True);args=ap.parse_args()
project=args.project.resolve();assert (project/'src').is_dir()
shared=project/'runs/oracle_gradient_residual23/frozen'
if not shared.exists():
 shutil.copytree(HERE/'shared_frozen',shared)
 shutil.copy2(HERE/'shared_frozen/pnp_reference_config.yaml',shared.parent/'config.yaml')
for name in args.runs:
 dest=project/'runs'/name
 if dest.exists():raise FileExistsError(f'Refusing to overwrite existing experiment: {dest}')
 shutil.copytree(HERE/name,dest)
 if name=='NeckUNet39':shutil.copytree(HERE/'shared_frozen/src',dest/'code/src')
 print('STAGED',dest)
