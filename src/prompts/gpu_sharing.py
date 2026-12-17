# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Rules added to an agent's prompt when the run leases its GPUs (a ``gpu_sharing`` section).

The text is the same for every agent (``src/gpu_lease``). A task whose own checks are long keeps the GPU
to itself for the whole task and gets no extra text.
"""


def gpu_sharing_guidance(sharing: dict | None) -> str:
    """``sharing`` is the task's lease plan plus ``agents_per_gpu``; ``None`` when the run has no leases."""
    if not sharing or sharing.get("exclusive") or not sharing.get("process_cap_s"):
        return ""
    others = int(sharing["agents_per_gpu"]) - 1
    minutes = int(sharing["process_cap_s"] // 60)
    take = ("- A process takes the GPU when it first initializes the ROCm runtime (its first use of the device, "
            "from PyTorch, Triton, HIP or any other ROCm program) and keeps it until it exits.")
    rules = []
    if others:
        intro = (f"In this run the GPU is shared with {others} other agent{'s' if others != 1 else ''} and "
                 "with the framework's evaluations. Only one of them uses it at a time, so your measurements "
                 "are not disturbed, but your commands take turns:")
        rules.append(
            f"{take} If the GPU is busy, the process waits at that point and prints "
            "`aka-gpu: waiting for the GPU` to stderr; this is a queue, not a hang. Time in which you only wait "
            "for it is not counted against your time budget; time in which you go on working while a command "
            "waits is. Allow for the wait when you set a timeout on a command, and "
            "run a long command in the background rather than cancel it.")
    else:
        intro = "In this run every process that uses the GPU is registered with the framework:"
        rules.append(take)
    rules.append(
        f"- One process may hold the GPU for at most {minutes} minutes. A process over the limit is stopped "
        "(a line starting with `aka-gpu:` on stderr, then SIGTERM). Run correctness and performance as "
        "separate commands when one command would not fit.")
    rules.append(
        "- Do not leave a process that has used the GPU running idle or in the background (a Python REPL, a "
        "notebook kernel, a server): " + ("the other agents wait for it." if others else
                                          "it keeps holding the GPU, and that time is counted as yours."))
    rules.append(
        "- The device is chosen for you and is always device 0 inside your processes. Do not set "
        "`ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES`.")
    rules.append(
        "- Use the GPU only through the installed ROCm runtime. Device use that goes around this "
        "registration is detected from outside the container, and the task's result is then rejected.")
    return f"\n\n## {'Shared GPU' if others else 'GPU use'}\n\n{intro}\n\n" + "\n".join(rules)
