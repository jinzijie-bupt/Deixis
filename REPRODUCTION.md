# Training, evaluation and paper numbers

## Training

Use one environment per row and install `requirements/NAME.txt` together with the external software below. We list versions where we recorded them.

| Environment | Entry points | External software and recorded versions |
|---|---|---|
| `pointer` | `point.py`, `train_pointer.py`, pointer process for evaluation | Hugging Face Transformers 4.57.1 with `Qwen3VLForConditionalGeneration`. We used PyTorch 2.7.0+cu128. |
| `xvla` | `train_xvla.py`, X-VLA inference | Official X-VLA repository at `6bc2513` for the data recipe, optimiser and endpoint. We used PyTorch 2.7.0+cu128. Use a trusted local X-VLA model directory with its Transformers model and processor code. |
| `pi05` | `train_pi05.py`, `serve_pi05.py`, VLABench π0.5 process | Physical Intelligence openpi and openpi-client, with the PyTorch `PI0Pytorch` implementation and `pi05_libero` config. Use openpi's own environment and PyTorch integration. |
| `libero` | `eval_libero_cf.py` | LIBERO-CF as `libero.libero`, with `set_success_any_conditions` and `evaluate_conditions`. Uses robosuite 1.4.0 and MuJoCo 3.3.2. |
| `libero` | `eval_negation.py`, `eval_libero_pro.py` | LIBERO-PRO as `libero.libero`, robosuite 1.4.0 and MuJoCo 3.3.2. Keep the two LIBERO forks in separate environments. |
| `vlabench` | `eval_vlabench.py` | VLABench with `VLABench.envs.load_env`, dm_control 1.0.22 and MuJoCo 3.2.2. Run the policy and pointer with their own Python executables. |

LIBERO policy replay also uses the original LIBERO task files. For LIBERO simulation install the X-VLA dependencies in the simulator environment when running X-VLA, or install openpi-client when running π0.5. All paths below are examples. Run any entry point with `--help` for its arguments.

```sh
python scripts/train_pointer.py --model weights/qwen --base pointer/train.npz --extra pointer/train_extra.npz --manifest pointer/DATA_MANIFEST.json --out outputs/pointer
python scripts/train_xvla.py --model weights/xvla --out outputs/xvla --object replay/object --libero90 replay/libero90 --spatial replay/spatial --relational replay/relational --depth replay/depth --cache replay/points.npz --camera geometry/camera.json --audit geometry/cf.json --protocol geometry/protocol.json --splits geometry/splits.json --bddl bddl_files/libero_object
python scripts/train_pi05.py --model weights/pi05 --out outputs/pi05 --cache replay/points.npz --cameras geometry/cameras.json --replay-meta outputs/xvla/run_meta.json
```

The base pointer NPZ stores PNG bytes in `frames_png` and rows with `f, text, x, y, kind, scene`. The extra NPZ supplies `role, bucket` in place of `kind, scene`. Use the manifest with `base_train` and `files.train_extra` digests. For negation add `--negation` with the four training shards, `--shard-manifest`, `--drops` for the frame exclusions and `--wording snapshot/inputs/WORDING_v2.json`.

Each replay source needs an index and episodes. The point cache holds `uv` and `uvp` with an adjacent JSON file containing `sha256` and an `index` by episode path. The depth directory contains `libero_replay_v0` and `libero90_u2_v1_cf6` sidecars. The geometry files define camera calibration and offsets, CF object pairs, placement exclusions and the task-to-object split. X-VLA reads LIBERO-Spatial files beside the supplied object BDDL folder. π0.5 uses the four source specs and episode-list digests in the local replay metadata. Its starting directory needs PyTorch weights and `assets/physical-intelligence/libero/norm_stats.json`. Use the same replay paths when making the caches and running training. When a replay has no camera matrix, π0.5 looks up its BDDL key in the camera file’s `cams` dictionary. Supply `--camera-sha256` with the expected digest for a regenerated camera cache. The default digest identifies the original camera file.

## Evaluation

Use a trusted JSON list of jobs. Each LIBERO job needs `id`, `bddl`, `init_file`, `episode`, `env_seed`, `instruction` and `max_steps`. Paths resolve under `--assets`. The CF fork also needs the benchmark condition strings in `conditions` and the instructed one in `faithful`. Supply optional `init_index` and `num_steps_wait` for resampled states. The negation command defaults to the 108 supplied jobs. For CF and PRO supply a manifest from the corresponding benchmark. Results resume by episode ID, so use a separate output directory for each configuration.

```sh
python scripts/eval_negation.py --assets snapshot --policy xvla --checkpoint weights/xvla --pointer weights/negation --pointer-python envs/pointer/bin/python --out outputs/negation
python scripts/eval_libero_cf.py --assets cf --jobs cf/jobs.json --policy xvla --checkpoint weights/xvla --pointer weights/base --pointer-python envs/pointer/bin/python --out outputs/cf
python scripts/serve_pi05.py --checkpoint weights/pi05 --port 8000 --out outputs/server --no_compile
```

Leave the π0.5 server running. In the simulator environment use

```sh
python scripts/eval_libero_pro.py --assets pro --jobs pro/jobs.json --policy pi05 --port 8000 --pointer weights/base --pointer-python envs/pointer/bin/python --out outputs/pro
python scripts/eval_vlabench.py --assets VLABench/VLABench --jobs vlb/jobs.json --out outputs/vlb --client xvla_ptr --model_dir weights/xvla-vlabench --policy-python envs/xvla/bin/python --pointer-python envs/pointer/bin/python --ptr_ckpt weights/pointer-vlabench
```

Camera matrices come from the simulator. For π0.5 use `--client pi05_v2 --second_view cam --wrist gate --frac 0.2` with the π0.5 Python and checkpoint. The instruction baselines take no pointer:

```sh
python scripts/eval_vlabench.py --assets VLABench/VLABench --jobs vlb/jobs.json --out outputs/vlb-xvla --client xvla --model_dir weights/baseline-xvla-vlabench --policy-python envs/xvla/bin/python
python scripts/eval_vlabench.py --assets VLABench/VLABench --jobs vlb/jobs.json --out outputs/vlb-pi05 --client pi05_v2 --second_view raw --prompt_mode verbatim --frac 0.2 --model_dir weights/baseline-pi05-vlabench --policy-python envs/pi05/bin/python
```

## Paper numbers

```sh
python reproduce/check_numbers.py --download --csv comparisons.csv
python reproduce/check_numbers.py --data-dir snapshot --csv comparisons.csv
```

Choose either command. Install the download dependency with `python -m pip install -e ".[download]"` for the first command. It uses a Hugging Face dataset snapshot. The second runs offline with the standard library. The script reads the paper source and figure values in `reproduce/paper`. It checks 2,193 paper entries across 18 tables, prose and figures, plus 63 data checks. It exits with status 1 on disagreement. Each CSV row gives the paper value, measurement, evidence category, sources and notes.

Most rates come from episodes. Parts of PRO, the first negation set and earlier comparisons have aggregate counts. Training quantities use recorded configurations and summaries. Four published comparison rates use transcribed values. Paired intervals retain all seeds of a sampled state or task. The Table 8 helper uses 10,000 state draws. Other contrasts use the streams and endpoints in the individual calculations.
