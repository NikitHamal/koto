"""Private ModelScope backup. Set MODELSCOPE_API_TOKEN and MS_NAMESPACE.

Usage: python scripts/backup_modelscope.py NAME model|dataset PATH [PATH ...]
Pass explicit files for datasets, or a planner run directory for model artifacts.
"""
import argparse
import os
from pathlib import Path

RUN_FILES = ('model.pt', 'ckpt.pt', 'tokenizer.json', 'log.jsonl', 'final_eval.json')


def upload(api, repo, kind, paths):
    files = []
    for path in paths:
        if path.is_symlink():
            raise ValueError('Pass real files, not links')
        if path.is_dir() and kind == 'model':
            files.extend(path / name for name in RUN_FILES)
        else:
            files.append(path)
    if not files or len({p.name for p in files}) != len(files):
        raise ValueError('Provide artifacts with unique file names')
    for path in files:
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing or empty artifact: {path.name}')
    api.create_repo(repo, repo_type=kind, visibility=1, exist_ok=True)
    if api.get_repo(repo, repo_type=kind).private is not True:
        raise RuntimeError('Private repository visibility not confirmed; upload cancelled')
    for path in files:
        api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name,
                        repo_id=repo, repo_type=kind, commit_message=f'Backup {path.name}')
        print('uploaded', path.name, '->', repo, f'({kind}, private)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('kind', choices=['dataset', 'model'])
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    os.environ.setdefault('MODELSCOPE_ENDPOINT', 'https://www.modelscope.ai')
    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(os.environ['MODELSCOPE_API_TOKEN'])
    upload(api, os.environ['MS_NAMESPACE'] + '/' + args.name, args.kind, args.paths)


if __name__ == '__main__':
    main()
