"""Re-run the full pytest suite, then regenerate each aggregate experiment and compare bytes.
Run from any directory with the pinned Python environment: python -I -B reproduce.py
No source files or results are overwritten. Public sources must be reachable.
"""
from pathlib import Path
import gc,hashlib,json,os,subprocess,sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
V4=('renal_esrd_v4','simplex_duality_v4','rashomon_spectral_v4','conformal_survival_v4')
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
EXPERIMENTS=('molecular','molecular_weeks','polytope','thoracic','thoracic_sensitivity','uae','geo230858','geo142667','zenodo','zenodo_views')

V2=('molecular_v2','zenodo_microbiome','geo_v2','thoracic_tx90')
V3=('unified_semigroup_v3','geo_coalition_v3','uae_monotone_v2','thoracic_conformal_manski')
FROZEN_TEST_FILES=('conftest.py','test_ablation.py','test_compositional_v2.py','test_design_api.py','test_estimands.py','test_geo_tx90_v2.py','test_guards.py','test_manuscript_v2.py','test_microbiome_v2.py','test_pipeline.py')


def digest_paths(paths):
    return hashlib.sha256(b''.join((p.relative_to(ROOT).as_posix()+':'+hashlib.sha256(p.read_bytes()).hexdigest()+'\n').encode() for p in sorted(paths))).hexdigest()


def bundles(names):
    return [*(HERE/'results'/f'{n}.json' for n in names),*(ROOT/'07_Results/Figures'/f'Unified_{n}.{f}' for n in names for f in ('svg','png'))]


def main():
    td=digest_paths([ROOT/'05_Implementation/tests'/n for n in FROZEN_TEST_FILES]);
    if td!='a42b261bdc3ba045adfc54898a07aec65f53e52aec0cd6ee7e176bdbd9a24b6a':raise ValueError('one of the original 49-test source files changed')
    if digest_paths(bundles(V2))!='175c188684620e9f3c21ffe12c6515dc86f309d6df3b2f111e1cde6241374d14':raise ValueError('v2 artifacts changed')
    subprocess.run([sys.executable,'-I','-B','-m','pytest','-q','-p','no:cacheprovider'],cwd=ROOT,check=True)
    for name in EXPERIMENTS:
        print('Recomputing',name,flush=True);subprocess.run([sys.executable,'-I','-B',str(HERE/'run.py'),name,'check'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-I','-B',str(HERE/'contrast_figure.py'),'check'],cwd=ROOT,check=True)
    # Only artifacts actually replayed above belong in the original 32-file certificate.
    paths=sorted([*(HERE/'results'/f'{n}.json' for n in EXPERIMENTS),
                  *(ROOT/'07_Results/Figures'/f'Unified_{n}.{f}' for n in (*EXPERIMENTS,'forecast_contrasts') for f in ('svg','png'))])
    digest=hashlib.sha256(b''.join((p.relative_to(ROOT).as_posix()+':'+hashlib.sha256(p.read_bytes()).hexdigest()+'\n').encode() for p in paths)).hexdigest()
    if len(paths)!=32 or digest!='581f4c0aeee116ab93f673f1ee9185358c7a67098fd95adef5497ae43d50da65':
        raise ValueError('frozen checkpoint path/hash digest mismatch')
    print(json.dumps({'verified_files':len(paths),'aggregate_sha256':digest},sort_keys=True),flush=True)
    for family,names in [('v2',V2),('v3',V3)]:
        for n in names:
            print('Recomputing',n,flush=True);subprocess.run([sys.executable,'-I','-B',str(HERE/'run.py'),n,'check'],cwd=ROOT,check=True)
        d=digest_paths(bundles(names))
        if family=='v2' and d!='175c188684620e9f3c21ffe12c6515dc86f309d6df3b2f111e1cde6241374d14':raise ValueError('v2 replay certificate mismatch')
        if family=='v3' and d!='c1dbac90f4311d2c9f1876c97c65829e94d0b204053d6166f905fe66b8a4f61c':raise ValueError('v3 replay certificate mismatch')
        print(json.dumps({'family':family,'verified_files':3*len(names),'aggregate_sha256':d},sort_keys=True),flush=True)
    legacy=paths+bundles(V2)+bundles(V3)
    if len(legacy)!=56 or digest_paths(legacy)!='3f65addcd84437541bf169e62898373d81e7065ad600d6e24307604b1aa4178b':raise ValueError('frozen 56-file checkpoint changed')
    for n in V4:
        gc.collect();print('Recomputing',n,flush=True);subprocess.run([sys.executable,'-I','-B',str(HERE/'run.py'),n,'check'],cwd=ROOT,check=True)
    allfiles=legacy+bundles(V4)
    manifest=b''.join((p.relative_to(ROOT).as_posix()+':'+hashlib.sha256(p.read_bytes()).hexdigest()+'\n').encode() for p in sorted(allfiles))
    if (HERE/'V4_ARTIFACTS.sha256').read_bytes()!=manifest:raise ValueError('release path/hash manifest mismatch')
    subprocess.run([sys.executable,'-I','-B',str(HERE/'manuscript.py'),'check'],cwd=ROOT,check=True)
    print(json.dumps({'all_verified_artifacts':len(allfiles),'v4_sha256':digest_paths(bundles(V4)),'aggregate_sha256':digest_paths(allfiles),'frozen_test_source_digest':td},sort_keys=True))
if __name__=='__main__':main()
