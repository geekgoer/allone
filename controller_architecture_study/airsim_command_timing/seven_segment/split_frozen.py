"""Slice the frozen quantized Caffe graph and parameters at post-ReLU edges."""
import csv
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path

from caffe.proto import caffe_pb2
from google.protobuf import text_format

HANDOFF = Path("/handoff")
OUTPUT = Path("/output")
CUTS = {22: (4, 5), 16: (3, 4)}
PACKAGE_SHA = "1e0fa1a20fb7983dc6db4bd3c2859dde1fc349160d269e791247dacdef22ff94"
SUMS_SHA = "91d627d7564c4fbc77bc9658552a3c415301bf9bd828b30ccaf679efc5b48876"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(name, checksums):
    path = HANDOFF / name
    if sha(path) != checksums[name]:
        raise ValueError("frozen SHA-256 mismatch: " + name)
    return path


def validate_chain(net, depth, width):
    layers = net.layer
    if (len(layers) != 2 * depth + 2 or layers[0].type != "Input"
            or list(layers[0].input_param.shape[0].dim) != [1, 240, 1, 1]):
        raise ValueError("expected a 240x1x1 input and a plain deployed MLP")
    data, = layers[0].top
    for i in range(depth + 1):
        conv = layers[1 + 2 * i]
        wanted = width if i < depth else 4
        top = conv.name if i < depth else "output"
        if (conv.name != "conv_{:02}".format(i) or conv.type != "Convolution"
                or list(conv.bottom) != [data] or list(conv.top) != [top]
                or conv.convolution_param.num_output != wanted
                or list(conv.convolution_param.kernel_size) != [1]):
            raise ValueError("unsupported deployed convolution: " + conv.name)
        data = conv.name
        if i < depth:
            relu = layers[2 + 2 * i]
            if relu.type != "ReLU" or list(relu.bottom) != [data] or list(relu.top) != [data]:
                raise ValueError("expected an in-place ReLU: " + relu.name)


def slice_nets(graph, weights, count, width):
    edge, consumer = weights.layer[2 * count], weights.layer[2 * count + 1]
    producer = weights.layer[2 * count - 1]
    fix = list(edge.fixed_param.fix_info)[-2:]
    if (len(fix) != 2 or fix[0] != 8
            or fix != list(producer.fixed_param.fix_info)[2:4]
            or fix != list(consumer.fixed_param.fix_info)[:2]):
        raise ValueError("producer/ReLU/consumer frozen fix_info disagree at " + edge.name)
    prefix, suffix = [], []
    for net in (graph, weights):
        front, tail = caffe_pb2.NetParameter(), caffe_pb2.NetParameter()
        front.layer.extend(net.layer[:2 * count + 1])
        tail.layer.append(net.layer[0])
        tail.layer.extend(net.layer[2 * count + 1:])
        tail.layer[1].bottom[0] = tail.layer[0].top[0]
        if net is weights:
            tail.layer[0].fixed_param.ClearField("fix_info")
            tail.layer[0].fixed_param.fix_info.extend(fix)
        else:
            tail.layer[0].input_param.shape[0].dim[1] = width
        for before, after in zip(net.layer[2 * count + 1:], tail.layer[1:]):
            restored = caffe_pb2.LayerParameter()
            restored.CopyFrom(after)
            restored.bottom[0] = before.bottom[0]
            if restored != before:
                raise ValueError("unexpected change in a suffix layer")
        if list(front.layer) != list(net.layer[:2 * count + 1]):
            raise ValueError("unexpected change in prefix")
        prefix.append(front)
        suffix.append(tail)
    return prefix, suffix, fix


def compile_part(kernel, part, first, last, inch, outch, nodes):
    folder = OUTPUT / kernel
    folder.mkdir()
    proto, params = folder / "deploy.prototxt", folder / "deploy.caffemodel"
    proto.write_text(text_format.MessageToString(part[0]))
    params.write_bytes(part[1].SerializeToString())
    cmd = ["vai_c_caffe", "-p", str(proto), "-c", str(params), "-a", "/output/arch.json",
           "-o", str(folder), "-n", kernel]
    log_path = folder / "compile.log"
    with log_path.open("w") as log:
        print("COMMAND", " ".join(cmd), file=log, flush=True)
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    log = log_path.read_text()
    elf = folder / ("dpu_" + kernel + ".elf")
    with elf.open("rb") as stream:
        header = stream.read(64)
    graphs = list(folder.glob("*_kernel_graph.gv"))
    if (header[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", header, 16) != (1, 183)
            or len(graphs) != 1 or re.findall(r"type:\s*(\w+)", graphs[0].read_text()) != ["DPUKernel"]):
        raise ValueError("expected one ARM64 DPU kernel with no CPU fallback")
    for label, want in [("Kernel Name", kernel), ("Kernel Type", "DPUKernel"),
                        ("Total Node Count", str(nodes))]:
        if re.findall(r"^\s*" + label + r"\s*:\s*(\w+)\s*$", log, re.M) != [want]:
            raise ValueError("unexpected compiler field " + label)
    for label, want in [("Input Node(s)", "{}(0):1*1*{}".format(first, inch)),
                        ("Output Node(s)", "{}(0):1*1*{}".format(last, outch))]:
        got = re.findall(r"^\s*" + re.escape(label) + r"[^\n]*\n\s*([^\n]+)", log, re.M)
        if [re.sub(r"\s", "", line) for line in got] != [want]:
            raise ValueError("{}: expected {}, got {}".format(label, want, got))
    return dict(kernel=kernel, input_node=first, output_node=last, input_hwc=[1, 1, inch],
                output_hwc=[1, 1, outch], elf=str(elf.relative_to(OUTPUT)), elf_sha256=sha(elf),
                input_graph_sha256=sha(proto), parameters_sha256=sha(params),
                mapped_nodes=nodes, single_dpu_kernel=True, cpu_fallback=False)


def main():
    sums = HANDOFF / "SHA256SUMS.txt"
    if sha(HANDOFF / "manifest.json") != PACKAGE_SHA or sha(sums) != SUMS_SHA:
        raise ValueError("unknown handoff")
    checksums = {name: digest for digest, name in
                 (line.split() for line in sums.read_text().splitlines())}
    specs = ["// Generated from SHA-verified frozen quantized graphs.",
             "static const CutSpec kCuts[] = {"]
    reports = []
    with checked("models.csv", checksums).open() as stream:
        models = {int(r["logical_id"]): r for r in csv.DictReader(stream)}
    for mid, cuts in CUTS.items():
        model = models[mid]
        gp = checked(model["deploy_prototxt"], checksums)
        wp = checked(model["deploy_caffemodel"], checksums)
        graph = text_format.Parse(gp.read_text(), caffe_pb2.NetParameter())
        weights = caffe_pb2.NetParameter()
        weights.ParseFromString(wp.read_bytes())
        depth, width = int(model["hidden_layers"]), int(model["hidden_width"])
        validate_chain(graph, depth, width)
        weights_structure = [
            dict(name=x.name, type=x.type, bottom=list(x.bottom), top=list(x.top),
                 shape=[list(s.dim) for s in x.input_param.shape], fix=list(x.fixed_param.fix_info))
            for x in weights.layer
        ]
        (OUTPUT / ("frozen_weights_layers_{}.json".format(mid))).write_text(
            json.dumps(weights_structure, indent=2) + "\n")
        signature = lambda x: (x.name, x.type, tuple(x.bottom), tuple(x.top))
        if ([signature(x) for x in graph.layer[1:]] != [signature(x) for x in weights.layer[1:]]
                or weights.layer[0].name != graph.layer[0].name
                or list(weights.layer[0].top) != list(graph.layer[0].top)
                or list(weights.layer[0].fixed_param.fix_info) != [8, 4]
                or list(weights.layer[-1].fixed_param.fix_info)[2:4] != [8, 4]):
            raise ValueError("graph and weights use different edges or external fixed-point contract")
        for cut in cuts:
            report = dict(model=mid, cut=cut, depth=depth, width=width,
                          graph_sha256=sha(gp), weights_sha256=sha(wp))
            reports.append(report)
            try:
                front, tail, fix = slice_nets(graph, weights, cut, width)
                left, right = "conv_{:02}".format(cut - 1), "conv_{:02}".format(cut)
                root = "rs{}_h{}".format(mid, cut)
                report.update(after=weights.layer[2 * cut].name, fix_info=fix,
                              producer_output_scale=2.0 ** -fix[1],
                              consumer_input_scale=2.0 ** fix[1])
                report["front"] = compile_part(root + "a", front, model["input_node"],
                                               left, 240, width, cut)
                report["tail"] = compile_part(root + "b", tail, right, model["output_node"],
                                              width, 4, depth - cut + 1)
                specs.append('    {{{}, {}, {}, {}, "{}a", "{}", "{}", "{}b", "{}", "{}"}},'.format(
                    mid, cut, width, fix[1], root, model["input_node"], left,
                    root, right, model["output_node"]))
                print("COMPILED", mid, cut, fix, flush=True)
            except (ValueError, subprocess.CalledProcessError, OSError) as error:
                report["error"] = str(error)
                print("CUT_REJECTED", mid, cut, str(error), flush=True)
    (OUTPUT / "cuts.json").write_text(json.dumps(reports, indent=2) + "\n")
    if len(specs) == 2:
        raise SystemExit("no cuts passed compilation")
    (OUTPUT / "cut_specs.inc").write_text("\n".join(specs + ["};", ""]))


if __name__ == "__main__":
    main()
