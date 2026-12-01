"""Route every v18 experiment output into this matrix case's directory."""
from pathlib import Path
from omegaconf import OmegaConf, open_dict


def isolate_outputs(cfg, output):
    output = Path(output)
    with open_dict(cfg):
        cfg.runner.logger.log_path = str(output / 'logs')
        cfg.runner.per_worker_log_path = str(output / 'worker-logs')
        for kind in ('actor', 'rollout'):
            refresh = cfg[kind].model.refresh8
            refresh.phase_trace_dir = str(output / kind / 'phase-trace')
            refresh.record_dir = str(output / kind / 'cot')
        for mode in ('train', 'eval'):
            cfg.env[mode].video_cfg.video_base_dir = str(output / mode / 'video')
    resolved = OmegaConf.to_yaml(cfg, resolve=True)
    if '/candidate-shared-v18/' in resolved:
        raise ValueError('v18 output path remains in resolved matrix config')
    return cfg
