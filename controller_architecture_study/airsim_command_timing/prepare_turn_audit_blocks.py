"""Add post-flight receipt auditing to a private copy of the frozen Blocks."""

import argparse
from pathlib import Path
import shutil

from .prepare_blocks import replace_once


def prepare(source, output):
    output.mkdir(parents=True)
    for folder in ('Source','Content','Config','Plugins/AirSim/Source','Plugins/AirSim/Content'):
        shutil.copytree(source/folder,output/folder)
    for name in ('Blocks.uproject','diagnostic_settings.json','Plugins/AirSim/AirSim.uplugin'):
        shutil.copyfile(source/name,output/name)
    plugin = output/'Plugins/AirSim/Source'
    include = plugin/'AirLib/include'
    shutil.copyfile(Path(__file__).with_name('feature_telemetry.hpp'),
                    include/'common/falcon_features/feature_telemetry.hpp')
    api = include/'vehicles/multirotor/firmwares/simple_flight/SimpleFlightApi.hpp'
    old = '                        adopted_ns_=ended;'
    api.write_text(replace_once(api.read_text(encoding='utf-8'),old,
        old+'\n                        feature_sensor_->mark_adopted(incoming.id,ended);'),encoding='utf-8')
    server = plugin/'Vehicles/Multirotor/tagged_multirotor_server.hpp'
    old = '        rpc_server->bind("falconFeatureRead",'
    server.write_text(replace_once(server.read_text(encoding='utf-8'),old,'''        rpc_server->bind("falconFeatureAuditBegin", [](const std::string& name) {
            falcon_telemetry::sensor(name)->begin_audit();
            return true;
        });
        rpc_server->bind("falconFeatureAudit", [](const std::string& name) {
            return falcon_telemetry::sensor(name)->adoption_audit(name);
        });
'''+old),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prepare(args.source,args.output)
