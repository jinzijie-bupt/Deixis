"""Observation and action transforms for pi0.5 on VLABench.

They follow the public VLABench fork of openpi (config ``pi05_ft_vlabench_primitive``).
The state is the end-effector position in the robot frame, Euler angles and the gripper.
Actions are 7-D absolute targets. The policy predicts deltas for the first six dimensions.
Only numpy is imported at module level, so the simulator process can use the helpers.
"""

from pathlib import Path

import numpy as np

ROBOT_BASE = np.array([0.0, -0.4, 0.78])
REPLAN = 5
HORIZON = 10
GRIPPER_OPEN = 0.1


def state_from_ee(ee_state):
    from scipy.spatial.transform import Rotation as R

    ee = np.asarray(ee_state, np.float64)
    w, x, y, z = ee[3:7]
    euler = R.from_quat([x, y, z, w]).as_euler('xyz', degrees=False)
    return np.concatenate([ee[:3] - ROBOT_BASE, euler, ee[-1:]]).astype(np.float32)


def flow_noise(seed, horizon=HORIZON, dim=32):
    """Fixed starting noise, so an episode seed always gives the same actions."""
    return np.random.default_rng(int(seed) & 0xFFFFFFFF).standard_normal((horizon, dim)).astype(np.float32)


def gripper_is_open(value):
    return float(value) >= GRIPPER_OPEN


def model_config(dtype='bfloat16'):
    import dataclasses

    from openpi.models import pi0_config

    config = pi0_config.Pi0Config(pi05=True, action_horizon=HORIZON, discrete_state_input=False)
    return dataclasses.replace(config, pytorch_compile_mode=None, dtype=dtype)


def load_norm_stats(checkpoint):
    from openpi.shared import normalize

    path = Path(checkpoint) / 'assets' / 'vlabench' / 'norm_stats.json'
    return normalize.deserialize_json(path.read_text())


def _parse_image(image):
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    return np.moveaxis(image, 0, -1) if image.shape[0] == 3 else image


def build_transforms(norm_stats, config):
    """Return the input and output transforms in the order openpi applies them."""
    import dataclasses

    from openpi import transforms as T
    from openpi.training import config as train_config

    @dataclasses.dataclass(frozen=True)
    class VLABenchInputs(T.DataTransformFn):
        action_dim: int

        def __call__(self, data):
            inputs = {
                'state': T.pad_to_dim(data['observation/state'], self.action_dim),
                'image': {
                    'base_0_rgb': _parse_image(data['observation/image']),
                    'left_wrist_0_rgb': _parse_image(data['observation/second_image']),
                    'right_wrist_0_rgb': _parse_image(data['observation/wrist_image']),
                },
                'image_mask': {k: np.True_ for k in ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')},
            }
            if 'actions' in data:
                inputs['actions'] = T.pad_to_dim(data['actions'], self.action_dim)
            if 'prompt' in data:
                inputs['prompt'] = data['prompt']
            return inputs

    @dataclasses.dataclass(frozen=True)
    class VLABenchOutputs(T.DataTransformFn):
        def __call__(self, data):
            return {'actions': np.asarray(data['actions'][:, :7])}

    model = train_config.ModelTransformFactory()(config)
    delta = T.make_bool_mask(6, -1)
    inputs = [
        T.InjectDefaultPrompt(None),
        VLABenchInputs(action_dim=config.action_dim),
        T.DeltaActions(delta),
        T.Normalize(norm_stats, use_quantiles=True),
        *model.inputs,
    ]
    outputs = [
        *model.outputs,
        T.Unnormalize(norm_stats, use_quantiles=True),
        T.AbsoluteActions(delta),
        VLABenchOutputs(),
    ]
    return inputs, outputs


def load_policy(checkpoint):
    import safetensors.torch
    from openpi.models_pytorch import pi0_pytorch
    from openpi.policies import policy

    config = model_config()
    model = pi0_pytorch.PI0Pytorch(config)
    safetensors.torch.load_model(model, str(Path(checkpoint) / 'model.safetensors'), strict=False)
    model.paligemma_with_expert.to_bfloat16_for_selected_params('bfloat16')
    inputs, outputs = build_transforms(load_norm_stats(checkpoint), config)
    return policy.Policy(model, transforms=inputs, output_transforms=outputs, is_pytorch=True, pytorch_device='cuda')
