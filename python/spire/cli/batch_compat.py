"""``spire-batch-compat``: the C++ ``batch_tool`` command line, unchanged (src/batch_tool.cpp).

Options and outputs are those of the C++ tool: ``<prefix>_00000.png``…, ``<prefix>_summary.txt`` and, in
random mode, ``<prefix>_faulty.txt``. Like the C++, it reads no config file (it opens the misspelled
``global_settins.conf``), so the global settings are the defaults. Differences: missing option values and
malformed numbers are errors instead of crashes, and two extra options (not in the C++) are accepted:
``--engine exact|continuous`` and ``--seed N`` (random parameters and post-processing; default: the clock).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

from ..batch import BatchCreation, ToolCallback
from ..core.cformat import stod, stoi, str_split
from ..params import PARAMETER_NAMES, Params

HELP = """batch tool; create a large batch of projections

fixed parameters for the entire sweep:
   --membranes       : comma separated pairs of pos,width
                       ALWAYS includes a membrane of 0,0.03
                       can be disabled using filled_channels
   --filled_channels : comma separated number of 1 or 0.
                       1 is a filled channel, 0 can disable membranes
   --resolution      : two comma separated integers. Resolution in
                       x,y dimension
   --fn_prefix       : prefix to attach to all output files
   --mode            : (ordered) iterate through all paramter combinations
                     : (random)  pick random parameters
   --N               : number of projections to be computed (random mode only)
   --quadratic       : only allows quadratic projections, height is set to width (random mode only)
   --summary_format  : the format of the summary file (human,csv)
   --gaussian_noise  : adds gaussian noise to the image. provide magnitude as parameter
   --guassian_blur   : adds a gaussian blur to the image. Provide kernel size as parameter
   --add_grains      : adds grains to the image; comma separated parameters:
                     : grain_size_mu,grain_size_sigma,grain_number_mu,grain_number_sigam,intensity,blur,mix
   --skip            : comma separated list of parameters and strides (parameter0,n0,parameter1,n1,...)
                     : to keep constant for a number of computed projections
   --post_processing : post_processing mode, only applies specified filters to space
                       separated list of files. Must come last or will cause errors!
                       OVERWRITES FILES!!!!

sweep parameters, each parameter can be assign a comma separated list,
or a range given as start:stop:step
""" + ("Random mode: provide comma separated tupel. First character indicates random distribution, further floats"
       " are distribution parameters:\n") + """0: uniform, with parameters lower and upper bound: 0,lo,hi
1: normal, with parameters mu and sigma: 1,mu,sigma

last given parameter is increased most frequently, first least frequently
recommending using miller indeces as last ones, otherwise configurations
might be skipped
""" + "".join(f"   --{n}\n" for n in PARAMETER_NAMES) + "\n\n"


@dataclass
class CmdOptions:
    membranes: list[float] = field(default_factory=list)
    filled_channels: list[float] = field(default_factory=list)
    resolution: list[float] = field(default_factory=list)
    fn_prefix: str = ""
    sum_format: str = ""
    mode: str = "ordered"
    N: int = 0
    quadratic: bool = False
    gaussian_noise: float = -1
    gaussian_blur: float = -1
    grains: list[float] = field(default_factory=list)
    post_processing: list[str] = field(default_factory=list)
    to_skip: list[str] = field(default_factory=list)
    strides: list[int] = field(default_factory=list)
    engine: str = "exact"
    seed: int | None = None


def _split_and_map(s: str) -> list[float]:
    return [stod(x) for x in str_split(s, ",")]


def _strtoul(s: str) -> int:
    s = s.strip()
    digits = ""
    for ch in s.lstrip("+"):
        if not ch.isdigit():
            break
        digits += ch
    return int(digits) if digits else 0


def parse_cmd_options(argv: list[str], bc: BatchCreation, ops: CmdOptions) -> None:
    """``parse_cmd_options``: ``argv`` without the program name."""
    args = [""] + argv

    def nxt(i: int) -> str:
        if i + 1 >= len(args):
            raise ValueError(f"{args[i]}: missing value")
        return args[i + 1]

    for ii in range(1, len(args)):
        a = args[ii]
        for name in PARAMETER_NAMES:  # found at position 1 or 2 ("-name" or "--name"; any suffix)
            if a.find(name) in (1, 2):
                bc.add_parameter(name, nxt(ii))
        if a == "--membranes":
            ops.membranes = _split_and_map(nxt(ii))
        elif a == "--filled_channels":
            ops.filled_channels = _split_and_map(nxt(ii))
        elif a == "--resolution":
            ops.resolution = _split_and_map(nxt(ii))
        elif a == "--fn_prefix":
            ops.fn_prefix = nxt(ii)
        elif a == "--summary_format":
            ops.sum_format = nxt(ii)
        elif a == "--mode":
            ops.mode = nxt(ii)
        elif a == "--N":
            ops.N = _strtoul(nxt(ii))
        elif a == "--quadratic":
            ops.quadratic = True
        elif a == "--gaussian_noise":
            ops.gaussian_noise = stod(nxt(ii))
        elif a == "--gaussian_blur":
            ops.gaussian_blur = stod(nxt(ii))
        elif a == "--add_grains":
            split = str_split(nxt(ii), ",")
            if len(split) == 7:
                ops.grains = [stod(x) for x in split]
            else:
                print("--add_grains: wrong number of parameters", file=sys.stderr)
        elif a == "--skip":
            split = str_split(nxt(ii), ",")
            if len(split) % 2 == 0:
                for j, x in enumerate(split):
                    if j % 2 == 0:
                        ops.to_skip.append(x)
                    else:
                        ops.strides.append(stoi(x))
            else:
                print("incorrect format of --skip parameter", file=sys.stderr)
        elif a == "--post_processing":
            ops.post_processing.extend(args[ii + 1:])
        elif a == "--engine":
            ops.engine = nxt(ii)
        elif a == "--seed":
            ops.seed = int(nxt(ii))


def check_and_set_fixed_pars(ops: CmdOptions, p: Params) -> None:
    if len(ops.membranes) % 2 == 1:
        raise ValueError("odd number of parameters in membrane array found")
    if not any(ops.membranes[i] == 0 for i in range(0, len(ops.membranes), 2)):
        raise ValueError("couldn't find main membrane")
    if len(ops.filled_channels) != len(ops.membranes) + 1:
        raise ValueError("nr of channels mismatches number of filled_channels parameters")
    if len(ops.resolution) != 2:
        raise ValueError("error resolution; provide pair of x,z")
    p.set_membranes(list(ops.membranes))
    p.set_channel_fill([int(v) for v in ops.filled_channels])
    p.set_n_points_x(int(ops.resolution[0]))
    p.set_n_points_z(int(ops.resolution[1]))


def post_process_files(ops: CmdOptions) -> None:
    from .. import imaging as I

    for k, fn in enumerate(ops.post_processing):
        img = I.read_png(fn)
        seed = None if ops.seed is None else ops.seed + 2 * k
        I.write_png(I.post_process(img, ops.grains or None, ops.gaussian_blur, ops.gaussian_noise, seed), fn)


def run(argv: list[str]) -> int:
    if not argv:
        print(HELP, end="")
        return 0
    p = Params()
    ops = CmdOptions()
    try:
        seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv[:-1] else None
        bc = BatchCreation(p, seed)
        parse_cmd_options(argv, bc, ops)
        if any(s <= 0 for s in ops.strides):
            raise ValueError("--skip: strides must be positive")
        if not ops.post_processing:
            check_and_set_fixed_pars(ops, p)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    if ops.post_processing:
        post_process_files(ops)
        return 0
    cb_seed = None if ops.seed is None else ops.seed + 1
    with ToolCallback(ops.fn_prefix, ops.sum_format, ops.gaussian_noise, ops.gaussian_blur, ops.grains,
                      engine=ops.engine, seed=cb_seed) as cb:
        if ops.mode == "ordered":
            made = bc.do_loop(cb)
            print(f"made {made} projections")
        elif ops.mode == "random":
            print(f"creating {ops.N} random projections")
            with open(ops.fn_prefix + "_faulty.txt", "w") as faulty:
                for counter in range(ops.N):
                    skip = [ops.to_skip[k] for k, s in enumerate(ops.strides) if counter % s and counter > 0]
                    if not bc.set_random_parameters(ops.quadratic, skip):
                        faulty.write(f"{counter}  caught invalid_parameter_exception\n")
                    cb(bc, [])
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    raise SystemExit(main())
