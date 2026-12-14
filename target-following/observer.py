"""Record two targets without truncating a trajectory on the first hit."""
import os
from pathlib import Path
import numpy as np

def install(world, eval_episodes, eval_start_idx):
    envs = [e.unwrapped for e in world.envs.envs]
    assert len(envs) == 100
    run = world._run
    task = os.environ['AUDIT_TASK']
    mode = os.environ['AUDIT_MODE']
    folder = Path(os.environ['AUDIT_PATH'])
    film = bool(os.environ.get('AUDIT_FILM'))
    if task == 'pusht' and os.getenv('REPLAY_UNSEEDED')!='1':
        # The dataset supplies no physics reset seed. The unseeded setup can
        # leave different block velocities when _set_state advances physics.
        base_reset = world.reset
        def paired_reset(seed=None, options=None):
            assert seed is None
            return base_reset(seed=1000*int(os.environ['AUDIT_EV']), options=options)
        world.reset = paired_reset
    def state(e):
        if task == 'pusht':
            return np.asarray(e._get_obs()).copy()
        return e.agent_position.detach().cpu().numpy().copy()
    def record_run(*args, **kwargs):
        original = kwargs['on_step']
        assert kwargs['mode'] == 'wait'
        dest = np.stack([e.goal_state if task == 'pusht' else e.target_position.detach().cpu().numpy() for e in envs]).copy()
        field = 'goal_state' if task == 'pusht' else 'goal_proprio'
        assert np.allclose(world.infos[field].reshape(100,-1),dest)
        data = dict(episode=np.array(eval_episodes), start=np.array(eval_start_idx), target=dest)
        if task == 'pusht':
            data['body_start'] = np.asarray([[*e.block.velocity, e.block.angular_velocity,
                                             e.agent.angular_velocity] for e in envs])
        px = world.infos['pixels'].copy()
        goals = world.infos['goal'].copy()
        assert (goals!=np.roll(goals,50,axis=0)).reshape(100,-1).any(1).all()
        import hashlib
        digest=lambda val: hashlib.sha256(np.ascontiguousarray(val).tobytes()).hexdigest()
        data.update(image_hash=digest(px), target_hash=digest(goals))
        if film:
            np.savez_compressed(folder/'inputs.npz', pixels=px, goals=goals)
        states = [np.stack([state(e) for e in envs])]
        flags = []
        actions = []
        def observe(w):
            original(w)
            assert not w.truncateds.any()
            flags.append(w.terminateds.copy())
            states.append(np.stack([state(e) for e in envs]))
            actions.append(np.array(w.infos['action']).reshape(100,-1).copy())
            if film:
                np.savez_compressed(folder/f'frame_{len(flags):02d}.npz',pixels=w.infos['pixels'])
            # World has accumulated the original hit bits. Prevent wait-mode
            # freezing so either target can be scored over the entire budget.
            w.terminateds[:] = False
            if 'terminated' in w.infos:
                w.infos['terminated'] = np.zeros_like(w.infos['terminated'])
        kwargs['on_step']=observe
        result=run(*args,**kwargs)
        assert len(flags)==50
        q=np.stack(states)
        a=np.stack(actions)
        assert np.isfinite(q).all() and np.isfinite(a).all()
        if task=='pusht':
            hits=np.array([[envs[0].eval_state(d,s)[0] for d,s in zip(dest,row)] for row in q[1:]])
        else:
            hits=np.linalg.norm(q[1:]-dest,axis=-1)<16.
        assert np.array_equal(hits,np.stack(flags)),np.sum(hits!=np.stack(flags))
        np.savez_compressed(folder/'trace.npz', **data, state=q, action=a, native=np.stack(flags))
        print('DUAL_TRACE',task,mode,int(hits.any(0).sum()),flush=True)
        return result
    world._run=record_run
