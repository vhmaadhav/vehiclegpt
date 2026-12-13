import subprocess, os
os.makedirs("/content/logs", exist_ok=True)
log = open("/content/logs/run.log", "w")
p = subprocess.Popen(["bash", "/content/run.sh"], stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
print("started run pid", p.pid)
