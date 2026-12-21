"""Copy the frozen single-lane source and add a private offline board replay mode."""
from pathlib import Path
import shutil
import sys
import tarfile

from .complement_plan import OUT as OLD
from .pilot_runtime import replace


def prepare(runtime,live=False):
    runtime.mkdir(parents=True)
    for name in ('source','board','golden','warmups'):
        shutil.copytree(OLD/'runtime'/name,runtime/name)
    for name in ('profile.json','model_manifest.json'):
        shutil.copyfile(OLD/'runtime'/name,runtime/name)
    src=runtime/'source'
    shutil.copyfile(Path(__file__).with_name('constrained_board.hpp'),src/'constrained_board.hpp')
    replace(src/'ps_central_admission.cpp','#include "complement_stream.hpp"',
        '#include "complement_stream.hpp"\n#include "constrained_board.hpp"')
    replace(src/'ps_central_admission.cpp','        if (argc==3 && std::string(argv[1])=="--complement-stream") {',
        '        if (argc==4 && std::string(argv[1])=="--constrained-device") {\n'
        '            constrained_device(argv[2],argv[3]);\n            return 0;\n        }\n'
        '        if (argc==3 && std::string(argv[1])=="--complement-stream") {')
    if live:
        guard='            if (!segmented) infer_whole(w);'
        hook=Path(__file__).with_name('constrained_switch.inc').read_text(encoding='utf-8').rstrip()
        replace(src/'resource_pipeline.hpp',guard,hook+'\n'+guard)
    with tarfile.open(runtime/'source.tar','x') as tar:
        for name in ('source','board','golden','warmups'):
            tar.add(runtime/name,arcname=name)


if __name__=='__main__':
    prepare(Path(sys.argv[1]),'--live' in sys.argv[2:])
