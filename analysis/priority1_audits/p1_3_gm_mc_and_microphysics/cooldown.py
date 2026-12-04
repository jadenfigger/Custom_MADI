import subprocess,time

def cool():
 while True:
  r=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
  temp=int(r.stdout.strip())
  if temp<=75: break
  print('cooldown',temp,flush=True)
  time.sleep(15)
