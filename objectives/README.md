# Live objectives (pod loop)

`live.jsonl` is the verifier's objective queue for the pod loop
(proposals/pod_loop/DESIGN.md), one Objective per line. Write it with

    python scripts/make_objectives.py            # one debt scenario per pod

The verifier mounts this folder read-only at /objectives. Without
`live.jsonl` the verifier only idles.
