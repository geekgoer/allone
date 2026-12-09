"""Add a read-only collision event trace to a private Blocks source copy."""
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
    pawn=output/'Plugins/AirSim/Source/PawnSimApi.cpp'
    original='    ++state_.collision_info.collision_count;'
    statement='''
    const auto& event = state_.collision_info;
    UE_LOG(LogTemp, Display, TEXT("FALCON_GATE_CONTACT %s %llu %s %.6f %.6f %.6f"),
           UTF8_TO_TCHAR(getVehicleName().c_str()), static_cast<unsigned long long>(event.time_stamp),
           UTF8_TO_TCHAR(event.object_name.c_str()), event.position.x(), event.position.y(), event.position.z());'''
    pawn.write_text(replace_once(pawn.read_text(encoding='utf-8'),original,original+statement),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    prepare(args.source,args.output)
