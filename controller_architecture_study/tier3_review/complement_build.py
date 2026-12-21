"""Make a private single-lane variant of the accepted 13-model pilot."""
import shutil
import sys
import tarfile
from pathlib import Path

from .pilot_runtime import OUT, replace


def prepare(out):
    runtime = out / 'runtime'
    runtime.mkdir(parents=True, exist_ok=False)
    old = OUT / 'v2/runtime'
    for name in ('source', 'board', 'golden', 'warmups'):
        shutil.copytree(old / name, runtime / name)
    for name in ('profile.json', 'model_manifest.json'):
        shutil.copyfile(old / name, runtime / name)
    src = runtime / 'source'
    shutil.copyfile(Path(__file__).with_name('complement_stream.hpp'), src / 'complement_stream.hpp')
    replace(src / 'ps_central_admission.cpp', '} // namespace\n\nint main',
            '#include "complement_stream.hpp"\n} // namespace\n\nint main')
    replace(src / 'ps_central_admission.cpp',
            '        if (argc==3 && std::string(argv[1])=="--whole-model-goldens")',
            '        if (argc==3 && std::string(argv[1])=="--complement-stream") {\n'
            '            complement_stream(argv[2]);\n            return 0;\n        }\n'
            '        if (argc==3 && std::string(argv[1])=="--whole-model-goldens")')
    replace(src / 'resource_pipeline.hpp', 'fleet48=="fixed" && layouts.size()==3',
            'fleet48=="fixed" && layouts.size()==1')
    replace(src / 'resource_pipeline.hpp', '(layouts.size()==3 || layouts.size()==48)',
            'layouts.size()==1')
    replace(src / 'resource_pipeline.hpp',
            '    for (std::size_t i=0;i<layouts.size();++i) names.push_back("Drone"+std::to_string(i+1));',
            '    names.push_back("Drone2");  // the private single-aircraft AirSim configuration')
    with tarfile.open(runtime / 'source.tar', 'x') as tar:
        for name in ('source', 'board', 'golden', 'warmups'):
            tar.add(runtime / name, arcname=name)


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
