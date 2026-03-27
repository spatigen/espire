
<h1><em>
ESPIRE: A Diagnostic Benchmark for <span style="color: tomato;">E</span>mbodied <span style="color: tomato;">Sp</span>at<span style="color: tomato;">i</span>al <span style="color: tomato;">Re</span>asoning of Vision-Language Models
</em></h1>

<div align="center">
  <a href="https://arxiv.org/abs/2603.13033"><img src="https://img.shields.io/badge/arXiv-2603.13033-b31b1b.svg?logo=arxiv" alt="arXiv"></a>
  <a href=""><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Benchmark-brightgreen" alt="HuggingFace Benchmark"></a>
  <a href="https://github.com/spatigen/espire-eval"><img src="https://img.shields.io/badge/Github-Eval-yellow?logo=github" alt="GitHub Repo"></a>
  <a href="https://spatigen.github.io/espire.io/"><img src="https://img.shields.io/badge/Website-ESPIRE-tomato?logo=" alt="Website"></a>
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
<!--
We rely on Docker for a reproducible runtime environment. The easiest way to set up the environment is to download our [prebuilt Docker image]() and load it with `docker load -i espire-cuda12.8-isaacsim4.5.tar`.

Alternatively, you can build it locally:
-->
We rely on Docker for a reproducible runtime environment. You can build the Docker image by:

```bash
git clone https://github.com/spatigen/espire.git
docker compose build espire
```

or create and start a container:

```bash
xhost +local:root
docker compose run --rm --service-ports espire bash
```

> ⚠️
> *ESPIRE* relies on 3D assets for rendering. Due to licensing constraints, we can currently release only a subset (see [asset details](./espire/data/assets/README.md)). We are working to secure permissions for the remaining assets. Stay tuned.

### Evaluation

We provide an implementation of the fully generative evaluation framework that adapts vision-language models to robotic tasks. Check out our evaluation [codebase](https://github.com/spatigen/espire-eval).

### Scene and Task Generation

*ESPIRE* systematically generates diverse environments with varying clutter levels and instructions — 148 task types · 65 instruction families · 3 difficulty levels (easy -> hard) · pick & place · 2 task scenes — enabling comprehensive evaluation of embodied spatial reasoning. Please refer to our [documentation](./scripts/README.md) for procedural generation of scenes and tasks.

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
