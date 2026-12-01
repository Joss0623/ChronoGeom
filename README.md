# ChronoGeom

**ChronoGeom: Distilling Temporal Transformation Laws from Language Models into Minimal Forecasters**

**In preparation for ICML 2027; not yet submitted.**

[Project page](https://joss0623.github.io/projects/chronogeom/) · [Research homepage](https://joss0623.github.io/)

[Working manuscript](paper/manuscript.pdf)

## Overview

Distill task-conditioned calendar maps together with their numerical readers into compact forecasters, using consensus shape targets and horizon centering to preserve the numerical base’s forecast level without LLM calls at inference.

## Model overview

![ChronoGeom model overview](assets/model.png)

The current working manuscript transfers a calendar map together with the numerical reader that interprets it. Coordinate alignment preserves the temporal frame, reader transfer preserves its initial interpretation, and peer-consensus shape distillation adapts the output. Horizon centering preserves the frozen numerical base’s forecast level. No LLM is called at deployment.

[Earlier model diagram](assets/model-original.png)

## Research focus

- Temporal transformation laws
- Map–reader interface distillation
- Consensus shape transfer
- Lightweight forecasting without inference-time LLM calls

## Implementation

The `code/` directory contains the available research implementation snapshot. Main entry points:

- [`code/models/ChronoGeomTimeBase.py`](code/models/ChronoGeomTimeBase.py)
- [`code/layers/ChronoGeomTimeBaseOfficial.py`](code/layers/ChronoGeomTimeBaseOfficial.py)
- [`code/run.py`](code/run.py)

Framework modules, dataset readers, and supporting experiments are kept with the model. Prepare the required datasets and pretrained language-model weights separately; these are not bundled with the code. Dataset locations and experiment defaults in the original scripts need to be set for your environment.

Install PyTorch for your hardware, then install the recorded dependencies:

```bash
cd code
pip install -r requirements.txt
```

Inspect the available training arguments before configuring your dataset:

```bash
cd code
python run.py --help
```

## Snapshot and verification

`release-manifest.json` records the SHA-256 of each released source file. This release was checked for Python syntax and obvious embedded credentials; it has not been retrained or certified to reproduce every paper table on a new machine.

## Acknowledgments and license

The implementation builds on existing forecasting research libraries. Original license notices are retained inside `code/`. Upstream sources include [Time-Series-Library](https://github.com/thuml/Time-Series-Library); the numerical backbone follows the TimeBase implementation recorded in the released sources. The paper and figures retain their respective authors' rights.
