import os,sys,shutil,threading,queue,tempfile,pathlib,subprocess,time
from concurrent.futures import ThreadPoolExecutor
base=pathlib.Path(os.environ['SCRATCH'])
src=base/'envs/dbkv-env'
out=base/'w3-router/fewshot-order-v1'
jobs=queue.Queue()
errors=[]
n=[0,0]
lock=threading.Lock()
with tempfile.TemporaryDirectory(prefix='w3-packed-',dir='/tmp') as temp:
 dest=pathlib.Path(temp)/'dbkv-env'
 jobs.put((src,dest))
 def worker():
  while True:
   pair=jobs.get()
   try:
    if pair is None:return
    a,b=pair
    if a.is_symlink():b.symlink_to(os.readlink(a))
    elif a.is_dir():
     b.mkdir()
     for entry in os.scandir(a):jobs.put((pathlib.Path(entry.path),b/entry.name))
    else:
     shutil.copy2(a,b)
     with lock:
      n[0]+=1;n[1]+=b.stat().st_size
      if n[0]%10000==0:print(n,flush=True)
   except Exception as e:errors.append((str(a),str(e)))
   finally:jobs.task_done()
 with ThreadPoolExecutor(32) as pool:
  fs=[pool.submit(worker) for i in range(32)]
  jobs.join()
  for f in fs:jobs.put(None)
  for f in fs:f.result()
 if errors:raise RuntimeError(errors[:10])
 print('copied',n,flush=True)
 subprocess.run([str(dest/'bin/python'),'-c','import sys,torch,vllm;print(sys.prefix,torch.__version__,vllm.__version__,flush=True)'],check=True)
 partial=out/'parallel-runtime.tar.zst.tmp'
 with partial.open('wb') as archive:
  t=subprocess.Popen(['tar','-C',temp,'-cf','-','dbkv-env'],stdout=subprocess.PIPE)
  z=subprocess.run(['zstd','-T8','-1','-c'],stdin=t.stdout,stdout=archive)
  t.stdout.close()
  if t.wait() or z.returncode:raise RuntimeError('archive failed')
 subprocess.run(['zstd','-t',str(partial)],check=True)
 partial.replace(out/'validated-env.tar.zst')
 print('published',flush=True)
