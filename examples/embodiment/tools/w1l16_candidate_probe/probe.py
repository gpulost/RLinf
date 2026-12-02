"""One-GPU W1L16 diagnostic. Never an exact replay of the lost original inputs."""
import json
import os
import time
from pathlib import Path
import numpy as np

# multiprocessing spawn imports the main module in each live-world/candidate child.
if __name__ == '__mp_main__':
    import robodojo_runtime.shared_world as shared_world
    from w1l16_trace import install
    install(shared_world, os.environ['W1_TRACE_OUTPUT'], os.environ.get('W1_REPLAY_INPUT'))


def main():
    import torch
    from omegaconf import OmegaConf, open_dict
    from ablation_ext import get_model
    from robodojo_runtime.bridge import VectorEnv
    from w1l16_trace import write_atomic

    out = Path(os.environ['W1_TRACE_OUTPUT']); out.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(os.environ['W1_SOURCE_CONFIG'])
    with open_dict(cfg):
        cfg.rollout.model.refresh8.phase_trace_dir = str(out / 'phase-trace')
        cfg.rollout.model.refresh8.record_dir = str(out / 'record')
    model_cfg = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
    model = get_model(model_cfg).eval().to('cuda:0')
    params = list(model.parameters())
    if not params or any(p.device.type != 'cuda' for p in params):
        raise RuntimeError('checkpoint policy is not fully resident on the test GPU')
    write_atomic(out/'resident.json', {'pid': os.getpid(), 'parameters': sum(p.numel() for p in params),
        'cuda_parameter_bytes': sum(p.numel()*p.element_size() for p in params),
        'gpu_name': torch.cuda.get_device_name(0), 'model_path': str(model_cfg.model_path)})
    task = OmegaConf.to_container(cfg.env.train.task_config, resolve=True)
    task['save_dir'] = str(out/'sim')
    if task.get('random') is not True or task.get('max_episode_steps') != 700:
        raise RuntimeError('expected random task and original 700-step episode limit')
    actions = np.zeros((16,50,14), dtype=np.float32)
    v = VectorEnv(task,16,[0]*16)
    try:
        v.reset(); v.get_obs()
        for chunk in range(14):
            t = time.monotonic()
            _, reward, term, trunc, info = v.step(actions)
            record = {'chunk': chunk+1, 'seconds': time.monotonic()-t,
                      'executed': [int(x['executed_steps']) for x in info],
                      'terminated': np.asarray(term).tolist(), 'truncated': np.asarray(trunc).tolist()}
            write_atomic(out/f'chunk-{chunk+1:02}.json',record)
            if record['terminated'] != [False]*16 or record['truncated'] != [chunk == 13]*16:
                raise RuntimeError('episode ended at a different point; not a comparable sample')
            if record['executed'] != [50]*16:
                raise RuntimeError('incomplete chunk; cannot claim the 13-chunk state')
        v.reset(env_idx=list(range(16))); v.get_obs()
        write_atomic(out/'result.json',{'status':'complete','physics_steps_per_lane':700,
                                      'reset_after_prior_chunks':13,'mock_action':'zeros'})
    finally:
        v.close()

if __name__ == '__main__':
    main()
