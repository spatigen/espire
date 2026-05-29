## Overview of Task Generation

Task generation with *ESPIRE* follows this pipeline:

```mermaid
flowchart LR
    A(Generate Scenes) --> B(Annotate Graspability) --> C(Generate Tasks);
```
By default, generated scene and task files are stored as:

- `data/scenes`
- `data/tasks`

### Quick Start

The one-line command for task generation is as follows:

```bash
bash scripts/compose.sh run --rm espire bash scripts/synthesize.sh
```

### Customize

`scripts/synthesize.sh` implements the pipeline by running the following scripts in a row:

1. `scripts/synthesize/scene.py`
2. `scripts/synthesize/annotation.py`
3. `scripts/synthesize/task.py --target-class pick`
4. `scripts/synthesize/task.py --target-class place`

If you want to have fine-grained control over generation, like per-family task counts, try:

```bash
bash scripts/compose.sh run --rm \
  -e SCENE_COUNT=100 \
  -e PICK_NUM_PER_FAMILY=2 \
  -e PLACE_NUM_PER_FAMILY=2 \
  espire \
  bash scripts/synthesize.sh
```
The above command will produce 100 scenes, and for each task family, it will generate 2 pick tasks and 2 place tasks.

If you want to place a cap on the total tasks, try:

```bash
bash scripts/compose.sh run --rm \
  -e SCENE_COUNT=100 \
  -e PICK_TOTAL_TASK_LIMIT=40 \
  -e PLACE_TOTAL_TASK_LIMIT=40 \
  espire \
  bash scripts/synthesize.sh
```
This will produce 100 scenes, 40 pick tasks, and 40 place tasks, without enforcing balanced distribution over task families.

The generated tasks can be exported as task bundles:

```bash
bash scripts/compose.sh run --rm -T espire \
  bash -c '$PROJECT_PYTHON scripts/export/task.py \
    --task-root data/tasks \
    --scene-root data/scenes \
    --output-dir data/runtime/task_exports'
```

Each bundle contains `scene.usd`, `world_view.png`, and `task_info.yaml`.

## Scene Preview

Capture shelf/table previews for generated scenes:

```bash
bash scripts/compose.sh run --rm -T espire \
  bash -c '$PROJECT_PYTHON scripts/export/preview.py \
    --scene-root data/scenes \
    --output-dir data/runtime/scene_previews'
```

## Evaluation

For evaluation and manual model probing, you need to start the necessary services first:

```bash
bash scripts/compose.sh up
```

This runs both `scripts/service/server.py` and `scripts/service/curobo.py` and keeps them alive.
