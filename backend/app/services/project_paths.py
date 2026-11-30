"""Resolve relocated project files without changing historical database/evidence values."""
from pathlib import Path, PureWindowsPath
from ..config import BACKEND_ROOT, get_settings
PROJECT_ROOT=BACKEND_ROOT.parent
PORTABLE_ROOTS={'backend','experiments','videos','documents','models','GroundingDINO'}

def resolve_project_path(stored, *, root=None, source_root=None):
    """Prefer an existing current-root copy of a known project-owned path.
    Preserve external paths and fall back to the original if no local copy exists.
    Relative paths are rooted at Project, independent of the working directory.
    Historical JSON/DB strings are never modified.
    """
    root=Path(root or PROJECT_ROOT).resolve()
    native=Path(stored)
    windows=PureWindowsPath(str(stored))
    absolute=native.is_absolute() or windows.is_absolute()
    if not absolute:
        parts=windows.parts
    else:
        old=source_root if source_root is not None else get_settings().source_project_root
        if old:
            try:parts=windows.relative_to(PureWindowsPath(old)).parts
            except ValueError:return native
        else:
            # Both supplied Windows installations retain the same Project folder name.
            positions=[i for i,p in enumerate(windows.parts) if p.casefold()==root.name.casefold()]
            if not positions:return native
            parts=windows.parts[positions[-1]+1:]
        if '..' in parts:raise ValueError('Project file escapes the project root')
        if not parts or parts[0] not in PORTABLE_ROOTS:return native
        if parts[0]=='backend' and (len(parts)<2 or parts[1]!='storage'):return native
    candidate=root.joinpath(*parts).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('Project file escapes the project root')
    # Preserve old experiment references without rewriting historical JSON/DB.
    if not candidate.exists() and len(parts)==2 and parts[0]=='experiments':
        folder={'.json':'JSON','.py':'Python'}.get(candidate.suffix.lower())
        if folder:
            organized=(root/'experiments'/folder/parts[1]).resolve()
            if not organized.is_relative_to(root):
                raise ValueError('Project file escapes the project root')
            if organized.is_file():
                return organized
    if candidate.exists():
        return candidate
    if absolute and native.exists():
        return native
    return candidate
