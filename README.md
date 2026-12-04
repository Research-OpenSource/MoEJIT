# MoEJIT

This repository implements the MoEJIT paper's predictor and scheduler for Megatron training. It predicts start times and per-peer send volumes for forward expert-parallel (EP) dispatch and combine. When the load-balancing loss indicates uneven routing, leaf proxies schedule from post-gate forecasts. For balanced routing, the controller plans from pre-gate estimates. Each rank checks for a release decision before the original NCCL call and proceeds immediately if none is ready.

## Set up

Use Python 3.12, NCCL-enabled PyTorch, and Megatron-Core 0.15.2 with eager `alltoall`, dropless `aux_loss` routing, TP/PP/CP of one, and activation recomputation disabled. From the repository root on each training host:

```bash
git submodule update --init -- third_party/NetJIT
export PYTHONPATH="$PWD:$PWD/third_party/NetJIT${PYTHONPATH:+:$PYTHONPATH}"
```

The submodule pins the upstream [NetJIT predictor](https://github.com/NetJIT-GitHub/NetJIT/tree/699ce3d149a3b239c6fffc85fc6829e9c6855730/predictor). The MoEJIT core and its NetJIT runtime dependency contain 1,126 and 3,811 physical lines of Python, respectively (4,937 total). This count includes comments and blank lines and excludes upstream examples and trace data.

## Run

With this repository on `PYTHONPATH`, start one controller and one proxy per leaf. Use UDP `host:port` endpoints for `CENTER` and the comma-separated `LEAF_NODES`. Each proxy's `LEAF_ID` is its zero-based list index. `LINK_GBPS` is the shared-link capacity in Gbit/s.

```bash
# On the controller host
python -m moejit.control center --center "$CENTER" --nodes "$LEAF_NODES" --gbps "$LINK_GBPS"

# On each proxy host
python -m moejit.control leaf --leaf "$LEAF_ID" --center "$CENTER" --nodes "$LEAF_NODES" --gbps "$LINK_GBPS"
```

On every rank, export `CENTER`, a unique `MOEJIT_JOB_ID` per job, and comma-separated `MOEJIT_RANK_LEAVES` in EP-rank order. After distributed initialization:

```python
import os
from moejit.megatron_adapter import install

with install(model, job=os.environ["MOEJIT_JOB_ID"],
             rank_leaves=[int(x) for x in os.environ["MOEJIT_RANK_LEAVES"].split(",")],
             endpoint=os.environ["CENTER"]) as runtime:
    train(model)  # Your existing Megatron training loop
    print(runtime.stats())  # Forecasts sent, releases applied, collectives held
```

Timing forecasts begin after the first observation of a path. For an earlier pre-gate forecast, call `runtime.prepare_forward(local_tokens, row_bytes)` before each microbatch forward, using bytes per hidden-state row. For T5, token counts can be keyed by `encoder` and `decoder`. For jobs spanning multiple EP groups, pass the job-wide `loss_group` on all participating ranks.
