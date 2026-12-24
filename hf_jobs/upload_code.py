import sys,os
from huggingface_hub import HfApi
api=HfApi(); assert api.whoami()['name']=='aishwaryanevrekar'
R='aishwaryanevrekar/tryon-judge-data'
api.create_repo(R,repo_type='dataset',private=True,exist_ok=True); assert api.repo_info(R,repo_type='dataset').private
root='/Users/milindnevrekar/Desktop/tryon-judge-v2'
api.upload_folder(repo_id=R,repo_type='dataset',folder_path=root,path_in_repo='code',allow_patterns=['synth/**','train/**','eval/**','core/**','baseline/**','hf_jobs/**','labels/**','integrations/**','*.toml','*.txt','app.py'],ignore_patterns=['**/._*','._*','**/.DS_Store','**/__pycache__/**','**/PRIVATE_NOTES.md','hf_results/**'],commit_message='Code for round 2')

assert api.repo_info(R,repo_type='dataset').private
print('private, uploaded',[f for f in api.list_repo_files(R,repo_type='dataset')][:80])
