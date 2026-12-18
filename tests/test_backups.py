from pathlib import Path
from runpy import run_path
from unittest.mock import Mock

import pytest

backup = run_path(str(Path(__file__).resolve().parents[1] / 'scripts/backup_modelscope.py'))


@pytest.mark.parametrize('private', [False, None, True])
def test_model_backup_requires_verified_visibility(tmp_path, private):
    api = Mock()
    api.get_repo.return_value.private = private
    for name in (*backup['RUN_FILES'], '.ms_upload_cache', 'unrelated.tmp'):
        (tmp_path / name).write_bytes(b'test')
    args = api, 'owner/planner', 'model', [tmp_path]
    if private:
        backup['upload'](*args)
        assert [call.kwargs['path_in_repo'] for call in api.upload_file.call_args_list] == list(backup['RUN_FILES'])
    else:
        with pytest.raises(RuntimeError):
            backup['upload'](*args)
        api.upload_file.assert_not_called()
    api.create_repo.assert_called_once_with('owner/planner', repo_type='model', visibility=1, exist_ok=True)


def test_finalizer_preserves_finished_run_and_rejects_partial(tmp_path):
    import subprocess
    import shutil
    import os
    if not shutil.which('flock') or not shutil.which('bash'):
        pytest.skip('Linux training box only')
    root = Path(__file__).resolve().parents[1]
    (tmp_path / 'scripts').mkdir()
    script = tmp_path / 'scripts/box_finalize.sh'
    shutil.copyfile(root / 'scripts/box_finalize.sh', script)
    run = tmp_path / 'runs/planner_20m'
    run.mkdir(parents=True)
    (run / 'log.jsonl').write_text('{"eval":{"step":500}}\n')
    (tmp_path / 'configs').mkdir()
    shutil.copyfile(root / 'configs/planner_20m.json', tmp_path / 'configs/planner_20m.json')
    env = dict(os.environ, MS_NAMESPACE='test', MODELSCOPE_API_TOKEN='placeholder')
    marker = run.parent / 'FINAL_DONE'
    assert subprocess.run(['bash', str(script)], env=env).returncode != 0
    assert not marker.exists()
    marker.write_text('existing')
    subprocess.run(['bash', str(script)], env=env, check=True)
    assert marker.read_text() == 'existing'
