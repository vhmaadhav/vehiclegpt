import subprocess
cmd = ("echo '--- run.log'; tail -n 15 /content/logs/run.log; echo '--- carla server'; tail -n 12 /content/logs/carla_server.log | cut -c1-220; "
       "echo '--- rec'; tail -n 5 /content/logs/rec_lane_departure.log 2>/dev/null; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader; ps -eo pid,etime,args | grep -E 'CarlaUE4|carla_bridge' | grep -v grep | cut -c1-120 | head -4")
p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(p.stdout[-6000:])
