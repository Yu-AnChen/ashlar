# Running ASHLAR reactively

## Install

If you don't already have [miniconda](https://docs.conda.io/en/latest/miniconda.html)
or [Anaconda](https://www.anaconda.com/products/individual), download the python
3.x version and install. Then, run the following commands from a terminal (Linux/Mac)
or command prompt (Windows):

Create a named conda environment with python 3.10:

```bash
conda create -y -n rcashlar python=3.10 openjdk pyqt
```

Activate the conda environment and pip install aslar from GitHub:

```bash
conda activate rcashlar
python -m pip install "ashlar @ git+https://github.com/yu-anchen/rc-ashlar@afr-2025.5.1"
```

## Streaming Orion OME-TIFF assembly

`rcashlar-orion` streams each cycle into one channel-ordered, lossless,
tiled OME-BigTIFF. It retains the original registration, channel selection,
illumination correction, mask and flip settings. No new arguments are required.

```bash
rcashlar-orion slide.pysed.ome.tif --output slide.ome.tif \
    --n-jobs 4 --temp-dir /local/fast-scratch
```

- `--n-jobs` limits concurrent assembly workers. The writer also considers
  CPU availability, channel count and the space for complete tile rows.
- `--assembly-memory-mb 512` sets a **per-process target in MiB** shared by
  workers for output regions, blend weights, cached boundary fields and
  reduced levels. Without it, the writer uses up to 1 GiB, reduced to a
  quarter of available RAM when Linux host or container limits are detected.
  The Python API uses `PyramidWriter(..., assembly_memory_mb=512)`.
- This target excludes Python/JVM overhead, registration, tissue masks,
  field processing and codec buffers. A region needs at least one output
  tile and its float32 weights (6 MiB for a 1024 × 1024 uint16 tile). Very
  small budgets may reduce parallelism or require rereading boundary fields.
- `--temp-dir` takes precedence over `ASHLAR_TMPDIR` and then the output
  directory. Mount this directory in the container if using Docker. Prefer
  fast local storage. The final file is staged next to the destination and
  replaces it only after the TIFF writer closes successfully.

Small mosaics share dense blend weights. Large ones use horizontal bands,
or sections of a tile row if needed. The normal 2× pyramid is reduced
directly from finished tiles. Reduced levels use RAM if they fit within
a quarter of the target. Otherwise, allow room on scratch for two consecutive
uncompressed reduced levels, about 31.25% of the uncompressed base volume
for a large slide. A 50,000 × 50,000 × 20 uint16 slide may need about
29.1 GiB of scratch, in addition to the final output. Custom reduction
factors that do not divide the tile size and custom strip layouts use the
previous TIFF readback path.

### Checking performance on Athena

Run one slide at a time, keeping inputs and registration options fixed. Test
automatic memory selection first, then repeat with `--assembly-memory-mb 512`
and `--assembly-memory-mb 2048` if the task has RAM to spare. Use distinct
output directories. Compare the logged mosaic time, peak RSS from
`/usr/bin/time -v`, free space on scratch during each run and all decoded
pyramid levels. The reduced temporary files can be anonymous, so a directory
listing may undercount space. Use the same mount and worker count in each run.

For a repeatable local comparison with the previous revision, see
[the synthetic benchmark](../../benchmarks/streaming.py). Run regression tests
from the repository root with `python -m pytest -q tests` in an ASHLAR
environment with the Bio-Formats JAR installed.

## Workflow

1. 1-target-folder mode
    - pickle file (`.ashlar.pkl`) not present (❌)
        - `stitch` raw image, will generate:
            - 1 pickle file (`.ashlar.pkl`)
            - 2 QC plot PDFs
    - pickle file (`.ashlar.pkl`) present (✅)
        - `assemble` mosaic, will generate:
            - 1 pyramidal image (`.ashlar.ome.tif`)

2. 2-target-folder mode
    - pickle files (`.ashlar.pkl`): ✅ ❌
        - `register` the second to the first, will generate
            - 1 pickle file (`.ashlar.pkl`) for the second folder
            - 1 QC plot PDF
    - pickle files (`.ashlar.pkl`): ✅ ✅
        - `assemble` each folder to generate pyramidal OME-TIFFs

3. (Optional) Combine multiple OME-TIFFs into one single OME-TIFF

    ```text
    NAME
        rcashlar combine

    SYNOPSIS
        rcashlar combine <flags>

    FLAGS
        --input_dir=INPUT_DIR
            Type: str | pathlib.Path
            Default: '.'
        -g, --glob_file_pattern=GLOB_FILE_PATTERN
            Type: str
            Default: '*/*.ashlar*.ome.tif'
        --output_path=OUTPUT_PATH
            Type: Optional[str | pathlib.Path]
            Default: None
        --input_files=INPUT_FILES
            Type: Optional[list]
            Default: None
        --dna_file=DNA_FILE
            Type: Optional[str]
            Default: None
        --dna_channel_number=DNA_CHANNEL_NUMBER
            Type: int
            Default: 0
        --flip_image_x=FLIP_IMAGE_X
            Default: True
        --flip_image_y=FLIP_IMAGE_Y
            Default: False
        --overwrite=OVERWRITE
            Type: bool
            Default: False
    ```

    __Parameter details:__
    - Use `--input_dir` and `--glob_file_pattern` to search and sort
      automatically in lexicographical order.
    - If `--output_path` is not provided, the default output path is
      `{input-dir}/{name-of-input-dir}-combined.ome.tif`.
    - Use `--input_files` to customize files and file ordering to combine. In
      the format of:

      ```bash
      --input_files "[r'path/to/file1.ome.tif', r'path/to/file2.ome.tif']"
      ```

    - Use `--dna_file` to point to an image file that its DNA channel will be
      the first channel in the combined image. Other channels in this image will
      not be written to the combined image.
    - Use `--dna_channel_number` to specify DNA channel index; default is 0
      (first channel).

## Example scenario and commands

NOTE: The following commands are executed in the `rcashlar` conda environment,
which can be activated by running

```bash
conda activate rcashlar
```

1. Slide being imaged for the first time, this scan serves as a reference, and all the
   successive scans will be registered to it.
   - Run `pysed`
   - Run `rcashlar stitch`

        ```bash
        rcashlar stitch /project/demo/21-2D474_001-2D01@20230523_173947_224759
        ```

   - (Optional) run `rcashlar assemble`

        ```bash
        rcashlar assemble /project/demo/21-2D474_001-2D01@20230523_173947_224759
        ```

2. Slide being imaged for the second time. This scan does not have antibody
   stains. It serves as background and autofluorescence.
   - Run `pysed`
   - Run `rcashlar register` to the first scan

        ```bash
        rcashlar register /project/demo/21-2D474_001-2D01@20230523_173947_224759 /project/demo/21-2D474_001-2D01@20230523_180743_729614
        ```

3. Slide stained with antibodies and being imaged for the third time.
    - Run `pysed`
    - Run `rcashlar register` to the first scan

        ```bash
        rcashlar register /project/demo/21-2D474_001-2D01@20230523_173947_224759 /project/demo/21-2D474_001-2D01@20230523_183243_352969
        ```

    - (Optional) run `rcashlar assemble` to generate a pyramidal OME-TIFF

4. Combine the assembled images into a single OME-TIFF.
    - Run `rcashlar combine` on the `demo/` directory

        ```bash
        rcashlar combine --input_dir /project/demo
        ```

## Command reference

1. Stitch

    ```text
    NAME
        rcashlar stitch

    SYNOPSIS
        rcashlar stitch PATH <flags>

    POSITIONAL ARGUMENTS
        PATH
            Type: str | pathlib.Path

    FLAGS
        -r, --raw_endwith=RAW_ENDWITH
            Type: str
            Default: 'pysed.ome.tif'
        -c, --channel=CHANNEL
            Type: int
            Default: 0
        --max_shift=MAX_SHIFT
            Type: float
            Default: 15
        -a, --alpha=ALPHA
            Type: float
            Default: 0.01
        --max_error=MAX_ERROR
            Type: Optional[float | None]
            Default: None
        -f, --filter_sigma=FILTER_SIGMA
            Type: float
            Default: 1.0
    ```

1. Register

    ```text
    NAME
        rcashlar register

    SYNOPSIS
        rcashlar register REF_PATH MOVING_PATH <flags>

    POSITIONAL ARGUMENTS
        REF_PATH
            Type: str | pathlib.Path
        MOVING_PATH
            Type: str | pathlib.Path

    FLAGS
        -r, --raw_endwith=RAW_ENDWITH
            Type: str
            Default: 'pysed.ome.tif'
        --channel_ref=CHANNEL_REF
            Type: Optional[int | None]
            Default: None
        --channel_moving=CHANNEL_MOVING
            Type: Optional[int | None]
            Default: None
        -m, --max_shift=MAX_SHIFT
            Type: float
            Default: 15
        -f, --filter_sigma=FILTER_SIGMA
            Type: float
            Default: 1.0
    ```

1. Assemble

    ```text
    NAME
        rcashlar assemble

    SYNOPSIS
        rcashlar assemble PATH <flags>

    POSITIONAL ARGUMENTS
        PATH
            Type: str | pathlib.Path

    FLAGS
        -o, --output_path=OUTPUT_PATH
            Type: Optional[str | pathlib.Path]
            Default: None
        -c, --channels=CHANNELS
            Type: Optional[list[int] | None]
            Default: None
    ```

