"""Validate saved simulator sources, including runs made before the studies moved."""
import hashlib
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def check_version(stage, extra=None, *, reference=None):
    version = (stage/'version').read_bytes()
    if reference is None:
        reference = stage.parent/'pilot/version'
    if version != reference.read_bytes():
        raise ValueError('Different pilot and study builds')
    revision = (stage/'environment').read_text().splitlines()[0]
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Invalid recorded revision')

    # In the original layout all three runners were direct children of experiments/.
    runner = stage.parents[1]
    entries = [line.split() for line in version.decode().splitlines()]
    files = {name: digest for digest, name in entries}
    moved = runner != ROOT and '../v2.0/experiment.cpp' in files
    prefix = '../' if runner == ROOT or moved else '../../'
    binary = prefix+'v2.0/build/experiment'
    required = {'run.sh', binary, prefix+'v2.0/experiment.cpp', prefix+'v2.0/simulation.hpp'}
    if extra:
        required.add(prefix+'v2.0/'+extra)
    if not required <= files.keys() or len(files) != len(entries):
        raise ValueError('Incomplete or duplicate build records')

    def git(*args):
        return subprocess.check_output(['git',*args],cwd=REPO)

    # Use the recorded Git tree when the current checkout has newer sources.
    # A relocated runner is identified by its original content, not its folder name.
    for name,digest in files.items():
        if not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise ValueError(name)
        if name == binary:
            continue
        if name == 'run.sh':
            path = runner/name
        elif name.startswith(prefix) and re.fullmatch(
                r'v[12]\.0/(Makefile|\w+\.(hpp|cpp))',name[len(prefix):]):
            path = ROOT.parent/name[len(prefix):]
        else:
            raise ValueError(name)
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        if moved and name == 'run.sh':
            tree = git('ls-tree','-r','--name-only',revision,'experiments').decode().splitlines()
            candidates = [p for p in tree if re.fullmatch(r'experiments/[^/]+/run\.sh',p)]
        else:
            candidates = [path.relative_to(REPO).as_posix()]
        if not any(hashlib.sha256(git('show',revision+':'+p)).hexdigest()==digest
                   for p in candidates):
            raise ValueError(f'Source mismatch for {name} at {revision}')
    return revision
