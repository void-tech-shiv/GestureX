"""Inspect local artefacts without downloading or loading untrusted checkpoints."""
import hashlib,zipfile
from pathlib import Path

def inspect_task(path):
    p=Path(path)
    with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    info={'name':p.name,'bytes':p.stat().st_size,'sha256':digest,'format':'MediaPipe task','archive_entries':[]}
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            info['archive_entries']=[{'name':i.filename,'bytes':i.file_size} for i in z.infolist()]
    return info
