"""Add a read-only collision event trace to a private Blocks source copy."""
import argparse
from pathlib import Path
import shutil

from .prepare_blocks import replace_once


def prepare(source, output, detailed=False):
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
    if detailed:
        statement += '''
    if (MyComp && OtherComp && (event.object_name.find("FullRoute_") == 0 ||
                               event.object_name.find("CollisionCalibration_") == 0)) {
        const auto q = toPose(getUUPosition(), getUUOrientation().Quaternion()).orientation;
        const auto local = MyComp->CalcBounds(FTransform::Identity);
        const auto scale = MyComp->GetComponentScale();
        UE_LOG(LogTemp, Display, TEXT("FALCON_CONTACT_DETAIL %s %llu %s %s %s %.8f %.8f %.8f %.8f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f"),
               UTF8_TO_TCHAR(getVehicleName().c_str()), static_cast<unsigned long long>(event.time_stamp),
               UTF8_TO_TCHAR(event.object_name.c_str()), *MyComp->GetName(), *OtherComp->GetName(),
               q.w(), q.x(), q.y(), q.z(), event.impact_point.x(), event.impact_point.y(), event.impact_point.z(),
               event.normal.x(), event.normal.y(), event.normal.z(), event.penetration_depth,
               local.Origin.X, local.Origin.Y, local.Origin.Z, local.BoxExtent.X, local.BoxExtent.Y, local.BoxExtent.Z,
               scale.X, scale.Y, scale.Z);
    }'''
    pawn.write_text(replace_once(pawn.read_text(encoding='utf-8'),original,original+statement),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--detailed',action='store_true')
    args=parser.parse_args()
    prepare(args.source,args.output,args.detailed)
