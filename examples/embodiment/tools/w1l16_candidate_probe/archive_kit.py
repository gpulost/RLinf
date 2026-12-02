"""Copy only Kit artifacts explicitly named in this run's stdout; retain originals."""
import glob
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

root=Path(sys.argv[1]); log=root/'probe.log'; destination=root/'kit-evidence'; destination.mkdir(exist_ok=True)
paths=set(re.findall(r"Logging to file:\s*['\"]?(/[^\s'\"]*kit_[^\s'\"]+\.log)",log.read_text(errors='replace')))
records=[]
for item in sorted(paths):
    source=Path(item)
    if not source.is_file():
        records.append({'path':item,'status':'missing'});continue
    for name in [item,*glob.glob(str(source.with_suffix(''))+'*.nvdbg'),*glob.glob(str(source.with_suffix(''))+'*.nv-gpudmp')]:
        src=Path(name); target=destination/src.name;shutil.copy2(src,target)
        digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        first,second=digest(src),digest(target)
        if first!=second:raise RuntimeError(f'Kit evidence changed while copying: {src}')
        records.append({'path':str(src),'copy':str(target),'sha256':second,'status':'copied'})
(root/'kit-evidence.json').write_text(json.dumps(records,indent=2)+'\n')
