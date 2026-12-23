"""Own-service preflight and validation-only NZ byte observation."""
import os
import subprocess
from time import sleep


def check_owned_service(output, service_pid, _attempts=12):
    status=subprocess.check_output(['npu-smi','info'],text=True)
    processes=subprocess.check_output(['ps','-eo','pid=,ppid=,comm=,args='],text=True)
    (output/'devices-before-engine.txt').write_text(status)
    (output/'processes-before-engine.txt').write_text(processes)
    rows={int(pid):(int(parent),comm,args) for pid,parent,comm,args in
          (line.split(None,3) for line in processes.splitlines())}
    allowed={service_pid}
    for _ in rows:
        for pid,(parent,_,_) in rows.items():
            if parent in allowed:allowed.add(pid)
    own=os.getpid()
    while own in rows and own not in allowed:
        allowed.add(own);own=rows[own][0]
    unrelated=[(pid,comm,args) for pid,(_,comm,args) in rows.items()
               if pid not in allowed and comm not in {'coder','ps'}]
    if unrelated:
        probes = {'npu-smi info', 'awk /^MemFree:/ { printf($2)}'}
        for program in ('/910B2/{getline; print $10" / "$12" MB"; exit}', '/910B2/{getline; print $6"%"; exit}'):
            probes.update((f'awk {program}', f"/bin/bash -c npu-smi info 2>/dev/null | awk '{program}' || echo n/a"))
        if _attempts > 1 and all(args in probes for _, _, args in unrelated):
            sleep(0.27)
            return check_owned_service(output, service_pid, _attempts - 1)
        raise RuntimeError('Paused: another task exists: '+repr(unrelated))
    npu_pids=[]
    for line in status.splitlines():
        fields=line.split('|')
        if (len(fields)>=7 and len(fields[1].split())==2
                and all(word.isdigit() for word in fields[1].split())
                and fields[2].strip().isdigit() and fields[-2].strip().isdigit()):
            npu_pids.append(int(fields[-2].strip()))
    if any(pid not in allowed for pid in npu_pids) or (not npu_pids and 'No running processes found' not in status):
        raise RuntimeError('Paused: NPU has an unrelated or unidentified owner')


def install_observer(worker):
    import torch
    from superload.hardware.device import Ascend
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
    connector=get_kv_transfer_group()
    adapter=connector.worker_adapter
    reader=Ascend(torch.npu.current_device())
    saved={};pending={}
    stats={'stored_pages':0,'retrieved_pages':0,'verified_bytes':0,'mismatched_pages':[]}
    connector._baseline_byte_check=stats
    store=adapter.batched_submit_store_requests
    load=adapter.batched_submit_retrieve_requests
    finished=adapter.get_finished

    def read_pages(op):
        torch.npu.synchronize()
        ids=op.block_ids[0] if isinstance(op.block_ids[0],list) else op.block_ids
        pages=[]
        for block in ids[:min(op.end//128,6)]:
            payload=[]
            for name,planes in sorted(adapter.kv_caches.items()):
                planes=(planes,) if isinstance(planes,torch.Tensor) else planes
                for plane in planes:
                    width=plane.stride(0)*plane.element_size()
                    payload.append(reader.download(plane.data_ptr()+block*width,width))
            pages.append(payload)
        return pages

    def observed_store(ids,ops,*args,**kwargs):
        for request,op in zip(ids,ops):
            if request.startswith('lmcache-verify-store') and not saved:
                for index,page in enumerate(read_pages(op)):saved[index]=page
                stats['stored_pages']=len(saved)
        return store(ids,ops,*args,**kwargs)

    def observed_load(ids,ops,*args,**kwargs):
        for request,op in zip(ids,ops):pending[request]=op
        return load(ids,ops,*args,**kwargs)

    def observed_finished(*args,**kwargs):
        sending,receiving=finished(*args,**kwargs)
        for request in receiving or ():
            if request in pending:
                for index,page in enumerate(read_pages(pending.pop(request))):
                    stats['retrieved_pages']+=1
                    if saved.get(index)!=page:stats['mismatched_pages'].append(index)
                    else:stats['verified_bytes']+=sum(len(span) for span in page)
        return sending,receiving
    adapter.batched_submit_store_requests=observed_store
    adapter.batched_submit_retrieve_requests=observed_load
    adapter.get_finished=observed_finished
    return {'installed':True}


def collect_observer(worker):
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group
    return get_kv_transfer_group()._baseline_byte_check


