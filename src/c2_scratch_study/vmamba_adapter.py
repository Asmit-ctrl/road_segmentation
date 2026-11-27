import ast
import hashlib
import sys
import types
from pathlib import Path
from functools import lru_cache

SOURCE_SHA256 = '572207a2b6553ff85d81b602eebda2041623073f01fc0c6d1280c5a2add040f6'

@lru_cache(maxsize=1)
def _load_official_module():
    """Load pinned source with unused Triton definitions excluded.

    The upstream single file has unconditional Triton decorators even after
    its optional Triton import fails. Only those three unused definitions are
    omitted from execution; the archived vendor source remains unmodified.
    Both this and official_cuda use the official torch cross-scan functions.
    """
    source_path = Path(__file__).parent/'vendor'/'vmamba_official.py'
    source = source_path.read_bytes()
    if hashlib.sha256(source).hexdigest()!=SOURCE_SHA256:
        raise ValueError('VMamba vendor source differs from the reviewed pinned official implementation')
    tree = ast.parse(source,filename=str(source_path))
    excluded = {'triton_cross_scan_flex','CrossScanTritonF','CrossMergeTritonF'}
    tree.body = [node for node in tree.body if getattr(node,'name',None) not in excluded]
    name = __package__ + '.vendor._vmamba_portable'
    module = types.ModuleType(name)
    module.__file__ = str(source_path)
    module.__package__ = __package__ + '.vendor'
    sys.modules[name] = module
    try:
        exec(compile(tree,str(source_path),'exec'),module.__dict__)
    except ImportError as exc:
        sys.modules.pop(name,None)
        raise RuntimeError('Install timm and fvcore; notebook setup installs these without replacing torch.') from exc
    module.WITH_TRITON = False
    module.selective_scan_reference = module.selective_scan_torch
    return module


