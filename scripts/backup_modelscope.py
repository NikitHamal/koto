"""Push datasets / checkpoints to PRIVATE ModelScope repos. Token is read from /tmp/ms_token (never stored in git).
usage: python scripts/backup_modelscope.py <repo_name> <repo_type: model|dataset> <path> [<path>...]"""
import os
import sys

from modelscope.hub.api import HubApi

name, rtype, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
os.environ.setdefault("MODELSCOPE_ENDPOINT", "https://www.modelscope.ai")  # token is valid on the .ai endpoint
api = HubApi()
api.login(open("/tmp/ms_token").read().strip())
user = os.environ.get("MS_NAMESPACE") or api.whoami().username
repo = f"{user}/{name}"
try:
    if rtype == "dataset":
        api.create_dataset(dataset_name=name, namespace=user, visibility=1, license="Apache License 2.0")
    else:
        api.create_model(model_id=repo, visibility=1, license="Apache License 2.0")
except Exception as e:  # already exists
    print("create:", str(e)[:160])
for p in paths:
    if os.path.isdir(p):
        api.upload_folder(repo_id=repo, folder_path=p, repo_type=rtype, commit_message=f"backup {p}")
    else:
        api.upload_file(path_or_fileobj=p, path_in_repo=os.path.basename(p), repo_id=repo, repo_type=rtype, commit_message=f"backup {p}")
    print("uploaded", p, "->", repo, f"({rtype}, private)")
