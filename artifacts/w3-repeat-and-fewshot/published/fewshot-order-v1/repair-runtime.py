import os, sys, csv, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
def repair(entry):
    local = dst / entry.name
    if entry.name.endswith('.dist-info'):
        if not local.is_symlink():
            fresh=dst.parent/(entry.name+'.fresh')
            shutil.copytree(entry,fresh,symlinks=True)
            if local.exists(): local.rename(dst.parent/(entry.name+'.partial'))
            fresh.rename(local)
    elif not os.path.lexists(local):
        local.symlink_to(entry)
entries=list(src.iterdir())
with ThreadPoolExecutor(20) as pool:
    list(pool.map(repair, entries))
for record in dst.glob('*.dist-info/RECORD'):
    with record.open() as f:
        for row in csv.reader(f):
            if len(row)<3: continue
            path=Path(row[0])
            if path.is_absolute() or '..' in path.parts or '__pycache__' in path.parts: continue
            target=dst/path
            p=dst
            for part in path.parts[:-1]:
                p=p/part
                if p.is_symlink(): break
            else:
                if target.is_symlink(): continue
                if target.is_file():
                    if not row[2] or target.stat().st_size==int(row[2]): continue
                    target.unlink()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(src/path)
print('Package index ready',flush=True)
