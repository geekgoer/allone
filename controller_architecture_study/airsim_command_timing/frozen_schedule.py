"""Read an indented frozen schedule without decoding every flight at once."""
import json
from mmap import ACCESS_READ, mmap
import os


def open_schedule(path):
    with path.open('rb') as source, mmap(source.fileno(),0,access=ACCESS_READ) as data:
        first_line=data.find(b'\n',0,256)
        nl=b'\r\n' if first_line>0 and data[first_line-1:first_line]==b'\r' else b'\n'
        start_marker=nl+b'  "rows": ['+nl
        end_marker=nl+b'  ]'
        row_end=nl+b'    }'
        row_boundary=row_end+b','+nl+b'    {'
        left=data.find(start_marker)
        if left<0:
            # Support small legacy fixtures serialized with other formatting.
            old=json.loads(data[:])
            return old,iter(old['rows'])
        start=left+len(start_marker)
        end=data.find(end_marker,start)
        if end<0:
            raise ValueError(f'Incomplete frozen schedule {path}')
        metadata=json.loads(data[:left]+b'\n  "rows": []'+data[end+len(end_marker):])

    def rows():
        with path.open('rb') as source, mmap(source.fileno(),0,access=ACCESS_READ) as data:
            pos=start
            while pos<end:
                boundary=data.find(row_boundary,pos,end)
                stop=end if boundary<0 else boundary+len(row_end)
                yield json.loads(data[pos:stop])
                pos=stop+1+len(nl)

    return metadata,rows()


def windows_memory():
    """Available physical and commit headroom in bytes, including reclaimable RAM."""
    if os.name!='nt':
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_=[('length',ctypes.c_uint32),('load',ctypes.c_uint32)]+[
            (name,ctypes.c_uint64) for name in ('physical','available','pagefile','commit_available',
                                               'virtual','virtual_available','extended')]
    status=Status()
    status.length=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError('Could not read available Windows memory')
    return status.available,status.commit_available
