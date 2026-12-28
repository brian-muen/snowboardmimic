"""Unitree G1 snowboarding tasks for mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from . import tasks

for _name, _cfg, _iters in (
  ("Ride", tasks.ride_cfg, 2000),
  ("Jump", tasks.jump_cfg, 3000),
  ("Spin", tasks.spin_cfg, 6000),
  ("Backflip", tasks.backflip_cfg, 6000),
  ("Grab", tasks.grab_cfg, 4000),
  ("Cork", tasks.cork_cfg, 8000),
  ("Freestyle", tasks.freestyle_cfg, 15000),
):
  register_mjlab_task(
    task_id=f"Snowboard-{_name}-G1",
    env_cfg=_cfg(),
    play_env_cfg=_cfg(play=True),
    rl_cfg=tasks.ppo_cfg(_iters),
  )
