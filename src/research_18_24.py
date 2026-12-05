"""Воспроизводимый запуск пунктов 18–24 без продолжения на пункт 25."""

import argparse
import importlib.metadata
from pathlib import Path
import platform

from threadpoolctl import threadpool_limits

from src import change_points, dependence, final_evaluation, generator, permutation, physics_features, surrogate_experiments
from src.data_contract import sha256
from src.eda import load_joined
from src.physics_features import read_json, save_json


def directory(parent,name):
    p=parent/name
    p.mkdir(parents=True,exist_ok=True)
    return p


def run(root, environment, phase, reuse_features=False):
    cfg=read_json(root/'config/research_18_24.json')
    out=directory(root/'artifacts/research_18_24',environment)
    if phase in ('prepare','all'):
        path=directory(out,'18_features')
        if not reuse_features:
            physics_features.run(root,path,cfg)
        lock=final_evaluation.freeze(root,out,cfg)
        print('P18_FROZEN',lock['selected'],flush=True)
    if phase in ('research','all'):
        assert sha256(out/'freeze.json')==(out/'freeze.sha256').read_text().strip()
        raw=load_joined(root).sort_index()
        assert len(raw)==1023
        tasks=read_json(root/'config/baselines.json')['tasks']
        best=change_points.run(raw,directory(out,'19_structure'),cfg)
        print('P19_OK',best,flush=True)
        effects=dependence.run(raw,directory(out,'20_dependence'),cfg)
        print('P20_OK',effects.to_dict('records'),flush=True)
        nulls=permutation.run(raw,tasks,directory(out,'21_permutation'),cfg)
        print('P21_OK',nulls.to_dict('records'),flush=True)
        fit,check,specs=generator.run(raw,directory(out,'22_generator'),cfg)
        save_json(out/'22_generator/generator_parameters.json',specs)
        print('P22_OK',len(fit),len(check),flush=True)
        control=surrogate_experiments.run(fit,check,specs,tasks,directory(out,'23_controls'),cfg)
        print('P23_OK',len(control),flush=True)
    if phase in ('evaluate','all'):
        assert (out/'23_controls/control_comparison.csv').exists()
        metrics=final_evaluation.evaluate(root,out,cfg)
        print('P24_OK',metrics[metrics.scope.eq('test')&metrics.selected_by_cv].to_dict('records'),flush=True)
        save_json(out/'run_manifest.json',dict(environment=environment,python=platform.python_version(),
                    scope='18–24',versions={name:importlib.metadata.version(name) for name in
                                           ('numpy','pandas','scipy','scikit-learn','catboost','openpyxl')},
                    files={str(p.relative_to(out)):sha256(p) for p in sorted(out.rglob('*'))
                                        if p.is_file() and p.name!='run_manifest.json'}))
        print('RESEARCH_18_24_OK',environment,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['prepare','research','evaluate','all'],default='all')
    parser.add_argument('--environment',choices=['local','colab'],default='local')
    parser.add_argument('--reuse-features',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(Path.cwd(),args.environment,args.phase,args.reuse_features)
