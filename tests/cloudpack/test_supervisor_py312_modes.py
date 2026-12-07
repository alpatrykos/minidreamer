"""Permission policy must survive tarfile filters and restrictive umasks."""
import io
import os
import tarfile

import pytest

from cloudpack.remote import supervisor


@pytest.mark.parametrize('umask', [0o000, 0o022, 0o077, 0o777])
@pytest.mark.parametrize('mode', [0o7000, 0o4755, 0o2777, 0o001])
def test_nested_tar_modes_are_independent_of_umask(tmp_path, umask, mode):
    snapshot = tmp_path / 'snapshot.tar'
    with tarfile.open(snapshot, 'w') as archive:
        # Parents may be omitted or appear after their children in an archive.
        for name, kind in [('directory/nested/file', tarfile.REGTYPE),
                           ('directory/nested', tarfile.DIRTYPE),
                           ('directory', tarfile.DIRTYPE),
                           ('implicit/parent/file', tarfile.REGTYPE)]:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.mode = mode
            member.size = 1 if kind == tarfile.REGTYPE else 0
            archive.addfile(member, io.BytesIO(b'x') if member.size else None)
    output = tmp_path / 'out'
    previous = os.umask(umask)
    try:
        supervisor.extract(snapshot, output)
    finally:
        os.umask(previous)
    for name in ['directory', 'directory/nested']:
        assert (output / name).stat().st_mode & 0o7777 == (mode & 0o777) | 0o700
    for name in ['directory/nested/file', 'implicit/parent/file']:
        assert (output / name).stat().st_mode & 0o7777 == (mode & 0o777) | 0o600
        assert (output / name).read_bytes() == b'x'
    for name in ['.', 'implicit', 'implicit/parent']:
        assert (output / name).stat().st_mode & 0o7777 == 0o700


@pytest.mark.parametrize('kind', [tarfile.SYMTYPE, tarfile.LNKTYPE,
                                 tarfile.CHRTYPE, tarfile.BLKTYPE, tarfile.FIFOTYPE])
def test_mode_fix_does_not_allow_links_or_special_files(tmp_path, kind):
    snapshot = tmp_path / 'snapshot.tar'
    with tarfile.open(snapshot, 'w') as archive:
        member = tarfile.TarInfo('directory/unsafe')
        member.type = kind
        member.mode = 0o7777
        member.linkname = 'target'
        archive.addfile(member)
    with pytest.raises(ValueError, match='links and special files forbidden'):
        supervisor.extract(snapshot, tmp_path / 'out')
    assert not (tmp_path / 'out/directory').exists()
