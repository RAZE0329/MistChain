"""The federation as separate processes: devices, fog nodes and the aggregation server talk over HTTP.

The simulator runs every role in one process, which is fast and repeatable. This package runs the
same decisions with each role in its own process, so a fog node is a program that can sit on a
gateway, not a step inside the server. With the same seed and one thread per process, a run here
gives the same records and global models as the simulator (tests/test_distributed.py checks it).
"""
