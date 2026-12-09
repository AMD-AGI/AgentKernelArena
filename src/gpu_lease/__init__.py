"""Time-sharing of one GPU between several agents (``gpu_sharing.agents_per_gpu`` > 1).

``shim.c`` is preloaded into every process of a worker container and takes a lease from that worker's
``broker`` when a process first initializes ROCm. ``session`` is the worker's side: it starts the broker, holds
the GPU exclusively around the framework's own evaluations, and reports the lease totals of a task.
``host_audit`` runs on the host and samples which container holds memory on which GPU; ``audit`` reads those
samples for an evaluation window. ``config`` reads the run configuration.

With one agent per GPU none of this is active and a run behaves as it did before.
"""
