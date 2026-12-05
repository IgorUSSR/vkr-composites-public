"""Один сквозной расчет, от оригинальных XLSX до проверки формы Streamlit."""
from hashlib import sha256
from pathlib import Path
from subprocess import Popen, STDOUT
from time import monotonic
import importlib.metadata
import json
import os
import platform
import shutil
import sys

root = Path.cwd()
logs = root / 'logs'
logs.mkdir()
status = []
env = dict(os.environ, PYTHONPATH=str(root / 'packages'), MPLBACKEND='Agg',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
           NUMEXPR_NUM_THREADS='1', PYTHONHASHSEED='0')
env.pop('PYTHONHOME', None)

def step(label, *args, artifact=None):
    print(f'НАЧАЛО {label}', flush=True)
    start = monotonic()
    with (logs / f'{label}.log').open('w', encoding='utf-8') as log:
        with Popen([sys.executable, *args], env=env, text=True, encoding='utf-8',
                   stdout=-1, stderr=STDOUT) as child:
            for line in child.stdout:
                log.write(line)
                if line.startswith(('P18_', 'P19_', 'P20_', 'P21_', 'P22_', 'P23_', 'P24_')):
                    print(line.rstrip()[:360], flush=True)
            code = child.wait()
    status.append(dict(step=label, returncode=code, seconds=round(monotonic()-start, 2)))
    (logs/'status.json').write_text(json.dumps(status, indent=2))
    if code:
        print((logs/f'{label}.log').read_text()[-7000:], flush=True)
        raise RuntimeError(f'{label}: код завершения {code}')
    if artifact:
        # Старые потребители используют путь local. Он указывает на результаты
        # текущего Colab, а не на эталонные данные или ранее обученные модели.
        (root/'artifacts'/artifact/'local').symlink_to('colab', target_is_directory=True)
    print(f'ГОТОВО {label} ({status[-1]["seconds"]} с)', flush=True)

cloud = ('--environment', 'colab')
source_hashes = json.loads((root/'config/source_hashes.json').read_text())
actual_hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in (root/'data/raw').glob('*.xlsx')}
assert source_hashes == actual_hashes
assert not (root/'artifacts').exists()

step('00_requirements', '-m', 'pip', 'install', '--target', str(root/'packages'),
     '-r', 'requirements.txt', '-r', 'app/requirements.txt')
versions = {dist.metadata['Name']: dist.version
            for dist in importlib.metadata.distributions(path=[str(root/'packages')])}
(logs/'environment.json').write_text(json.dumps(
    dict(python=sys.version, platform=platform.platform(), runtime=os.environ.get('VKR_RUNTIME', 'Локальный CPU'),
         inputs=actual_hashes, packages=versions, numpy_threads=1), indent=2))
step('01_tests', '-m', 'unittest', 'discover', '-s', 'tests', '-v')
step('02_data_contract', '-m', 'src.data_contract', *cloud)
step('09_eda', '-m', 'src.eda', *cloud)
step('10_11_cleaning', '-m', 'src.cleaning', *cloud, artifact='cleaning')
step('12_preprocessing', '-m', 'src.preprocessing', *cloud, artifact='preprocessing')
step('13_splits', '-m', 'src.splits', *cloud, artifact='splits')
step('13_preparation_report', '-m', 'src.preparation_report', *cloud)
step('14_baselines', '-m', 'src.baselines', *cloud, artifact='baselines')
step('14_baseline_report', '-m', 'src.baseline_report', *cloud)
step('15_17_models', '-m', 'src.evaluation', *cloud, artifact='model_experiments')
step('15_17_verify', '-m', 'src.verify_experiments', 'colab')
step('24_report_metrics', '-m', 'src.report_metrics')
step('18_24_research', '-m', 'src.research_18_24', *cloud, artifact='research_18_24')
step('18_24_verify', '-c', 'from pathlib import Path; from src.verify_research_18_24 import verify; print(verify(Path.cwd(), "colab"))')
step('24_figures', '-m', 'src.research_figures')
step('25_bundle', '-m', 'app.build')
step('25_streamlit', 'check_point26.py')

archive_root = root/'export'
archive_root.mkdir()
# Удаляем только временные псевдонимы, чтобы в ZIP не было второго экземпляра результатов.
for folder in (root/'artifacts').glob('*/local'):
    if folder.is_symlink():
        folder.unlink()
for name in ('artifacts', 'logs'):
    (root/name).rename(archive_root/name)
shutil.copy2(root/'app/composite_models.joblib', archive_root/'composite_models.joblib')
print((archive_root/'logs/25_bundle.log').read_text(), flush=True)
print((archive_root/'logs/25_streamlit.log').read_text(), flush=True)
print('ПУНКТ 26: СКВОЗНОЙ РАСЧЕТ ЗАВЕРШЕН', flush=True)
