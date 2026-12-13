# Prints the tails of the job and CARLA logs (short, bounded).
import subprocess
cmd = ("echo '--- job.log'; tail -n 25 /content/logs/job.log 2>/dev/null; "
       "echo '--- carla server log'; tail -n 15 /content/logs/carla_server.log 2>/dev/null; "
       "echo '--- procs'; ps -eo pid,etime,comm,args | grep -E 'CarlaUE4|python|job.sh' | grep -v grep | cut -c1-160 | tail -n 12; "
       "echo '--- disk'; df -h /content | tail -1; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader")
p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(p.stdout[-9000:])
