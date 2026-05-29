<h1><em>
ESPIRE: A Diagnostic Benchmark for <span style="color: tomato;">E</span>mbodied <span style="color: tomato;">Sp</span>at<span style="color: tomato;">i</span>al <span style="color: tomato;">Re</span>asoning of Vision-Language Models
</em></h1>

<div align="center">
  <a href="https://arxiv.org/abs/2603.13033"><img src="https://img.shields.io/badge/arXiv-2603.13033-b31b1b.svg?logo=arxiv" alt="arXiv"></a>
  <a href="https://github.com/spatigen/espire-eval"><img src="https://img.shields.io/badge/Github-Eval-brightgreen?logo=github" alt="GitHub Repo"></a>
  <a href="https://spatigen.github.io/espire.io/"><img src="https://img.shields.io/badge/Website-ESPIRE-tomato?logo=firefoxbrowser" alt="Website"></a>
</div>

## 📗 Overview

**TL;DR:** *ESPIRE* is a diagnostic benchmark for assessing embodied spatial reasoning of vision-language models within a simulated physical environment. It contains diverse objects and scenes that support spatial reasoning across different aspects and at varying levels of granularity.

<p align="center">
    <img src="https://arxiv.org/html/2603.13033v1/x1.png" width="90%" height="90%">
</p>

***Check out our [project website](https://spatigen.github.io/espire.io/) for more details!***

## 🛠️ Installation

### Requirements

- **OS**: Ubuntu 22.04
- **GPU**: NVIDIA RTX 4090
- **RAM**: 16GB+ Recommended
- **Docker**: [Install Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/)

### Setups

#### Overview

The flowchart below highlights what can be done with *ESPIRE*.

```mermaid
flowchart LR
    A("`_ESPIRE_ SERVER`") <--> B("`APPLICATIONS<br>(_Preview/Evaluation/Generation_)`");
```

#### Start the *ESPIRE* server

We rely on Docker for a reproducible server environment. You can build the Docker image by:

```bash
git clone https://github.com/spatigen/espire.git
cd espire
bash scripts/compose.sh build
```

The build will take about half an hour. After it finishes, you can start the *ESPIRE* service by:

```bash
bash scripts/compose.sh up
```

The above command will start a container named `espire`, you can interact with it in a new terminal by running:

```
docker exec -it espire /bin/bash
```

> ⚠️
> ***ESPIRE*** relies on 3D assets for rendering; please follow our [instructions](./data/README.md) to have them ready before starting the docker container.

<details>
  <summary>Local setup without Docker</summary>

- Setup:
  ```bash
  bash scripts/setup.sh
  source scripts/env.sh
  export OMNI_KIT_ACCEPT_EULA=yes
  ```
- If Vulkan init fails, verify the NVIDIA driver and check that `vulkaninfo` works.
- If you run headless or over SSH, make sure the display setup is valid.
- If Python build tools are missing, you may need:
  ```bash
  python3.10-dev python3.10-venv python3-pip build-essential git curl ninja-build pkg-config
  ```
- If X11 / OpenGL / EGL / GTK / Vulkan libraries are missing, you may need:
  ```bash
  libx* libgl* libegl1 libglib2.0-0 libgtk-3-0 libnss3 libvulkan1
  ```
</details>

#### Interact with the *ESPIRE* server

We provide a Jupyter notebook that demonstrates how to inspect the *ESPIRE* environment, including obtaining ego-centric and world-centric views. Check it out [here](./tutorial/preview.ipynb). Instructions for evaluation and task generation are provided in the following sections.

#### Interact with *ESPIRE* Through the GUI

The following command renders a scene from a pre-generated scene configuration:

```bash
bash scripts/compose.sh run --rm -T -e RENDER=0 espire \
  bash -c '$PROJECT_PYTHON scripts/export/gui.py data/scenes/00000.yaml'
```
Users may optionally set `RENDER=2` to enable RTX rendering, which offers faster rendering at the cost of reduced visual quality compared to the default mode.

### Evaluation

We provide an implementation of the fully generative evaluation framework that adapts vision-language models to robotic tasks. Please see our evaluation [codebase](https://github.com/spatigen/espire-eval) for details. We also provide an interactive Jupyter notebook [tutorial](./tutorial/eval.ipynb) that walks users through the complete evaluation pipeline.

### Scene and Task Generation

*ESPIRE* systematically generates diverse environments with varying clutter levels and instructions — 148 task types · 65 instruction families · 3 difficulty levels (easy -> hard) · pick & place · 2 task scenes — enabling comprehensive evaluation of embodied spatial reasoning. Please refer to our [generation guide](./tutorial/GENERATION.md) for procedural generation of scenes and tasks.

## :black_nib: Citation

```bibtex
@misc{zhao2026espire,
      title={ESPIRE: A Diagnostic Benchmark for Embodied Spatial Reasoning of Vision-Language Models}, 
      author={Yanpeng Zhao and Wentao Ding and Hongtao Li and Baoxiong Jia and Zilong Zheng},
      year={2026},
      eprint={2603.13033},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2603.13033}, 
}
```
