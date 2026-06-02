## Preparing the Required Assets

ESPIRE uses two sources of 3D assets: commercial assets from TurboSquid and free assets from NVIDIA and other public sources. Below, we describe how to download and preprocess them. The pipeline relies on a binary file, `payload.bin`, which contains encrypted commercial assets and instructions for patching raw assets.

Due to licensing constraints, NVIDIA assets cannot be redistributed. Users must download them manually. To streamline this process, we provide a unified pipeline for acquiring all required assets.

To access the download script, run the following command and enter `yes` when prompted:

```bash
python patch.py --project <ESPIRE_PROJECT_PATH>
```

This command will:

* Create `~/.espire/keys/espire.assets.key` if it does not already exist
* Generate a helper script `download.sh`
* Generate a guideline file `PATCH.md` in this directory

Please follow the instructions in `PATCH.md` to complete asset acquisition and patching.
