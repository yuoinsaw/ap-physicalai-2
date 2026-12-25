import sys,json,pathlib
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for n in sys.argv[1:]:
 d=pathlib.Path("logs")/n
 r=[[e.wall_time,e.step,e.value] for e in EventAccumulator(str(d)).Reload().Scalars("Training/mean_reward")]
 print(n,len(r),r[-1])
 (d/"rewards.json").write_text(json.dumps(r))
