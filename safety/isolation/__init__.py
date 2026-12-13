"""Fault-isolation proof for the VehicleGPT AI partition (issue #23).

- ai_worker.py   stand-in for the AI process under vehiclegpt-ai.service: sd_notify READY and
                 WATCHDOG pings, read-only access to the store, and a SIGUSR1 test allocation.
- probe.py       run inside the unit (ExecStartPre): which socket families the sandbox allows.
- fault_inject.py  on the Pi, under the user manager only: OOM, kill -9 and SIGSTOP of the AI unit
                 while the ingest unit keeps replaying; writes the timestamped proof.
"""
