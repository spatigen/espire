## Overview of Task Generation

Task generation with *ESPIRE* follows this pipeline:

```mermaid
flowchart LR
    A(Generate Scenes) --> B(Annotate Graspability) --> C(Generate Tasks);
```
Generated scenes and tasks will be stored as:

- `data/scenes`
- `data/tasks`

The one-line command for task generation is as follows:

```bash
docker compose run --rm --service-ports espire bash scripts/synthesize.sh
```
`scripts/synthesize.sh` implements the pipeline by running the following scripts in a row:

1. `scripts/synthesize/scene.py`
2. `scripts/synthesize/annotation.py`
3. `scripts/synthesize/task.py --target-class pick`
4. `scripts/synthesize/task.py --target-class place`

## Quick Start

Generate a set of evaluation tasks using the default settings:

```bash
docker compose run --rm --service-ports espire bash scripts/synthesize.sh
```
This will also start a temporary cuRobo service, which stops when the script exits.

If you want to have fine-grained control over generation, like per-family task counts, try:

```bash
SCENE_COUNT=100 \
PICK_NUM_PER_FAMILY=2 \
PLACE_NUM_PER_FAMILY=2 \
docker compose run --rm --service-ports espire bash scripts/synthesize.sh
```
The above command will produce 100 scenes, and for each task family, it will generate 2 pick tasks and 2 place tasks.

If you want to place a cap on the total tasks, try:

```bash
SCENE_COUNT=100 \
PICK_TOTAL_TASK_LIMIT=40 \
PLACE_TOTAL_TASK_LIMIT=40 \
docker compose run --rm --service-ports espire bash scripts/synthesize.sh
```
This will produce 100 scenes, 40 pick tasks, and 40 place tasks, without enforcing balanced distribution over task families.

The generated tasks can be exported as task bundles:

```bash
source scripts/env.sh
export OMNI_KIT_ACCEPT_EULA=yes
"$PROJECT_PYTHON" scripts/export/task.py \
  --task-root data/tasks \
  --scene-root data/scenes \
  --output-dir exported_tasks
```
Each bundle contains `scene.usd`, `world_view.png`, and `task_info.yaml`.

## Evaluation

For evaluation and  manual model probing, you need to start the necessary services first:

```bash
docker compose run --rm --service-ports espire bash scripts/serve.sh
```

This will run both `scripts/service/server.py` and `scripts/service/curobo.py` and keep them alive until the script exits.
