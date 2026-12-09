"""Inspect the one explicitly assigned GPU before a paper training job."""
import os
import subprocess
import time

def check_gpu():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not visible.isdecimal():
        raise RuntimeError('one explicitly assigned GPU required')
    uuid = subprocess.check_output(['nvidia-smi','-i',visible,'--query-gpu=uuid',
                                    '--format=csv,noheader'],text=True).strip()
    rows = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'],text=True).splitlines()
    pids = [int(row.split(',')[1]) for row in rows if row.split(',')[0].strip()==uuid]
    if any(pid!=os.getpid() for pid in pids):
        raise RuntimeError(f'assigned GPU {visible} in use by another process')
    return {'visible_gpu':int(visible),'uuid':uuid,'compute_pids_before':pids}



def gpu_receipt():
    for _ in range(240):
        record = check_gpu()
        info = subprocess.check_output(['nvidia-smi','-i',str(record['visible_gpu']),
               '--query-gpu=name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'], text=True).strip().split(', ')
        if int(info[1])==0:
            return {**record,'name':info[0],'utilization_percent':int(info[1]),'used_MiB':int(info[2]),'capacity_MiB':int(info[3])}
        time.sleep(1)
    raise RuntimeError('Assigned GPU still shows utilization')
