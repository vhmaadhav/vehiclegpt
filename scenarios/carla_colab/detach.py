# Starts /content/job.sh fully detached inside the VM and returns at once.
import subprocess, os
os.makedirs("/content/logs", exist_ok=True)
log = open("/content/logs/job.log", "w")
p = subprocess.Popen(["bash", "/content/job.sh"], stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
print("started pid", p.pid)
