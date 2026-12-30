# SPDX-License-Identifier: LGPL-3.0-or-later
import logging
import os

import deepmd
from deepmd.env import (
    GLOBAL_CONFIG,
    get_default_nthreads,
    global_float_prec,
)
from deepmd.utils.bibliography import (
    SOFTWARE_KEY,
    bibliography,
)
from deepmd.utils.hostlist import (
    get_host_names,
)

log = logging.getLogger(__name__)


# http://patorjk.com/software/taag. Font:Big"
_WELCOME = (
    r" _____               _____   __  __  _____           _     _  _   ",
    r"|  __ \             |  __ \ |  \/  ||  __ \         | |   (_)| |  ",
    r"| |  | |  ___   ___ | |__) || \  / || |  | | ______ | | __ _ | |_ ",
    r"| |  | | / _ \ / _ \|  ___/ | |\/| || |  | ||______|| |/ /| || __|",
    r"| |__| ||  __/|  __/| |     | |  | || |__| |        |   < | || |_ ",
    r"|_____/  \___| \___||_|     |_|  |_||_____/         |_|\_\|_| \__|",
)


def log_training_summary() -> None:
    """Report the build, execution device and distributed training environment."""
    import torch

    from deepmd.execution.runtime import (
        env,
    )

    nodename, nodelist = get_host_names()
    build_info = {
        "Installed to": "\n".join(deepmd.__path__),
        "Source": GLOBAL_CONFIG["git_summ"],
        "Source Branch": GLOBAL_CONFIG["git_branch"],
        "Source Commit": GLOBAL_CONFIG["git_hash"],
        "Source Commit at": GLOBAL_CONFIG["git_date"],
        "Float Precision": global_float_prec.capitalize(),
        "Build Variant": GLOBAL_CONFIG["dp_variant"].upper(),
        "PT Ver": f"v{torch.__version__}-g{torch.version.git_version[:11]}",
    }
    if len(nodelist) > 1:
        build_info["World Size"] = str(len(nodelist))
        build_info["Node List"] = ", ".join(set(nodelist))
    build_info["Running on"] = nodename
    build_info["Computing Device"] = str(env.DEVICE).upper()
    if env.DEVICE.type == "cuda":
        build_info["Device Name"] = torch.cuda.get_device_name(env.DEVICE)
    if torch.version.cuda is not None:
        build_info["CUDA_VISIBLE_DEVICES"] = os.environ.get(
            "CUDA_VISIBLE_DEVICES", "unset"
        )
    if torch.version.hip is not None:
        build_info["HIP_VISIBLE_DEVICES"] = os.environ.get(
            "HIP_VISIBLE_DEVICES", "unset"
        )
    if torch.version.cuda is not None or torch.version.hip is not None:
        build_info["Visible GPU Count"] = str(torch.cuda.device_count())

    world_size = os.environ.get("WORLD_SIZE")
    if world_size is not None:
        processes = f"{world_size} total"
        local_world_size = os.environ.get("LOCAL_WORLD_SIZE")
        if local_world_size is not None:
            processes += f", {local_world_size} on this node"
        build_info["Distributed Processes"] = processes

    intra, inter = get_default_nthreads()
    build_info["Num Intra Threads"] = str(intra)
    build_info["Num Inter Threads"] = str(inter)
    width = max(map(len, build_info)) + 2
    value_width = max(
        len(line) for value in build_info.values() for line in value.split("\n")
    )
    divider = "-" * (width + value_width)
    for line in _WELCOME:
        log.info(line)
    log.info("Please cite %s.", bibliography()[SOFTWARE_KEY].split("\n", 1)[0])
    log.info(divider)
    for key, value in build_info.items():
        for index, line in enumerate(value.split("\n")):
            label = f"{key}: " if index == 0 else ""
            log.info("%-*s%s", width, label, line)
    log.info(divider)
