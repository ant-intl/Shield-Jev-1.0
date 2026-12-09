import argparse,json,math,os,random,time
from pathlib import Path
from datetime import timedelta
from training.runtime.evaluation import evaluate, validation_metrics

def parser():
    from metrics.calibration import VALIDATION_METRICS
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--data", help="Legacy corpus argument; use --train_data and --valid_data")
    p.add_argument("--train_data", nargs="+", metavar="TRAIN_JSONL",
                   help="One or more train.jsonl files")
    p.add_argument("--valid_data", nargs="+", metavar="VALID_JSONL",
                   help="One or more validation.jsonl files")
    p.add_argument("--output", help="Explicit legacy output path; omit for a fresh structured run ID")
    p.add_argument("--project-root", help="Artifact project root; defaults to this source checkout")
    p.add_argument("--run-profile", default="custom", help="Stable recipe label included in automatic run IDs")
    p.add_argument("--dry-run", action="store_true", help="Print prospective run ID and paths without creating files or loading data/model")
    p.add_argument("--validate-every", type=int, default=0, help="Evaluate each validation dataset every N steps; zero disables")
    p.add_argument("--train-batch-size", type=int, default=1,
                   help="Number of training records in each forward pass")
    def shuffle_boolean(value):
        if value.lower() not in ('true','false'):
            raise argparse.ArgumentTypeError('--shuffle requires true or false')
        return value.lower()=='true'
    p.add_argument('--shuffle', type=shuffle_boolean, default=False,
                   help='false: preserve input-file and row order; true: globally shuffle loaded training rows')
    p.add_argument("--validation-rows", type=int, default=100, help="First N cases per validation file; -1 means all")
    p.add_argument("--validation-metrics", nargs="+", choices=VALIDATION_METRICS,
                   default=list(VALIDATION_METRICS),
                   help="Metrics computed for each train/validation dataset")
    p.add_argument("--validation-batch-size", type=int, default=1,
                   help="Number of validation records scored in one model forward pass")
    p.add_argument("--evaluation-log",
                   help="JSONL file receiving one train/validation metrics record per validation step")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--train-rows", type=int, default=1000, help="Maximum cases per training file; -1 means all")
    p.add_argument("--calibration-rows", type=int, default=128)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--candidate-token-budget", type=int, default=0,
                   help="Padded candidate tokens per forward; long rows replay chunks under one full-answer loss; zero disables")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--accumulation", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--brier-weight", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-every", type=int, default=0, help="Save adapter/head every N completed optimizer steps before validation; zero disables periodic saves")
    p.add_argument("--checkpoint-dir", help="Weight root: step-NNNNNN/ for periodic adapter/head and final/ for calibrated inference")
    p.add_argument("--checkpoint-archive", help="Verify and publish each saved snapshot to this archive directory before continuing")
    p.add_argument("--resume-training", help="Resume from a training-checkpoints/step-* directory with matching run identity")
    def boolean(value):
        if value.lower() not in ("true", "false"):
            raise argparse.ArgumentTypeError("Expected True or False")
        return value.lower() == "true"
    p.add_argument("--valid_before_train", "-valid_before_train", type=boolean, default=True)
    p.add_argument("--outputs", "-outputs",
                   help="Root directory for independent experiment outputs")
    p.add_argument("--data-check-only", action="store_true")
    p.add_argument("--method",choices=("v4",),default="v4")
    p.add_argument("--execution",choices=("ddp","batched","budget"),default="ddp")
    from training.runtime.optimization import TrainingMemoryPolicy
    p.add_argument("--batch-token-budget",type=int,default=TrainingMemoryPolicy.batch_token_budget)
    p.add_argument('--outer-checkpoint-tokens', type=int, default=TrainingMemoryPolicy.outer_checkpoint_tokens,
                   help='跨候选批次保留的填充 token 超过此阈值时增加外层重算')
    return p

def save_checkpoint(model, destination, step, training_state=None):
    """Publish complete inference weights atomically; never overwrite a checkpoint."""
    import tempfile, shutil
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=Path(tempfile.mkdtemp(prefix='.'+destination.name+'-',dir=destination.parent))
    try:
        model.save(temporary)
        (temporary/'temperature.json').write_text(json.dumps({'temperature':1.,'multi_choice_temperature':1.,'n':0,'split':None}))
        metadata = {'step':step,'method':model.method,'kind':'inference_weights','optimizer_state':training_state is not None}
        if training_state is not None:
            import torch
            from training.data.prepare_v5_lengths import file_hash
            torch.save(training_state, temporary/'training_state.pt')
            from training.data.storage import file_identity
            lightweight = training_state['method_state'].get('protocol') == 'file-stat-v1'
            identity = file_identity(temporary/'training_state.pt') if lightweight else file_hash(temporary/'training_state.pt')
            if lightweight:
                identity.pop('path')
            metadata.update(kind='training_and_inference_weights',
                            training_identity=training_state['method_state'],
                            consumed_samples=step * training_state['method_state']['policy']['global_batch'])
            metadata['training_state_identity' if lightweight else 'training_state_sha256'] = identity
        (temporary/'checkpoint.json').write_text(json.dumps(metadata))
        temporary.rename(destination)
    finally:
        if temporary.exists():shutil.rmtree(temporary)


def checkpoint_kind(step, args, stop_step):
    """Choose one periodic snapshot per completed optimizer update."""
    full_every = args.checkpoint_every
    if (step == getattr(args, "first_checkpoint_step", 0)
            or (full_every and step % full_every == 0)
            or (step == stop_step and stop_step < args.steps)):
        return "full"
    inference_every = getattr(args, "inference_checkpoint_every", 0)
    if step < args.steps and inference_every and step % inference_every == 0:
        return "inference"
    return None


def archive_uncheckpointed_outputs(output, completed_step):
    """Retain interrupted tails separately before deterministic checkpoint replay."""
    import shutil
    import tempfile
    output = Path(output)
    tail = output / 'interrupted'
    for name in ('training.jsonl', 'evaluation.jsonl'):
        path = output / name
        if not path.exists():
            continue
        kept, discarded = [], []
        for line in path.read_text().splitlines(keepends=True):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                discarded.append(line)
                continue
            (kept if record.get('step', 0) <= completed_step else discarded).append(line)
        if discarded:
            tail.mkdir(parents=True, exist_ok=True)
            with (tail / name).open('a') as stream:
                stream.writelines(discarded)
            path.write_text(''.join(kept))
    for name in ('validation', 'inference-checkpoints'):
        for path in (output / name).glob('step-*'):
            try:
                step = int(path.name[5:])
            except ValueError:
                continue
            if step > completed_step:
                tail.mkdir(parents=True, exist_ok=True)
                destination = Path(tempfile.mkdtemp(prefix=f'{name}-', dir=tail)) / path.name
                shutil.move(str(path), destination)


def stage_model_directory(source, destination, workers=16):
    """Copy a shared model directory to instance-local disk in parallel once per node."""
    from concurrent.futures import ThreadPoolExecutor
    import shutil
    src, dst = Path(source), Path(destination)
    if not src.is_dir():
        raise FileNotFoundError(f'Shared model source not found: {src}')
    if src.resolve() == dst.resolve():
        return
    dst.mkdir(parents=True, exist_ok=True)
    chunk_bytes = 16 * 1024 * 1024
    files = [p for p in src.rglob('*') if p.is_file()]

    def _copy_large(item, target, size, st):
        pending = target.with_name(target.name + f'.partial.{os.getpid()}')
        with pending.open('wb') as out_f:
            out_f.truncate(size)
        offsets = list(range(0, size, chunk_bytes))

        def _chunk(off):
            n = min(chunk_bytes, size - off)
            with item.open('rb') as rf:
                rf.seek(off)
                buf = rf.read(n)
            if len(buf) != n:
                raise IOError(f'Short read on {item} at {off}: {len(buf)} != {n}')
            fd = os.open(pending, os.O_WRONLY)
            try:
                written = 0
                while written < n:
                    written += os.pwrite(fd, buf[written:], off + written)
            finally:
                os.close(fd)

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            list(pool.map(_chunk, offsets))
        if pending.stat().st_size != size:
            pending.unlink(missing_ok=True)
            raise IOError(f'Size mismatch after staging {item}')
        os.utime(pending, ns=(st.st_atime_ns, st.st_mtime_ns))
        pending.replace(target)

    small_files = []
    for item in files:
        rel = item.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        st = item.stat()
        if target.exists() and target.stat().st_size == st.st_size and target.stat().st_mtime_ns == st.st_mtime_ns:
            continue
        if st.st_size >= 4 * chunk_bytes:
            _copy_large(item, target, st.st_size, st)
        else:
            small_files.append((item, target))

    def _copy_small(pair):
        item, target = pair
        pending = target.with_name(target.name + f'.partial.{os.getpid()}')
        shutil.copy2(item, pending)
        pending.replace(target)

    if small_files:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            list(pool.map(_copy_small, small_files))


def run(args, method=None):
    from training.runtime.run_identity import prepare_training_run, validate_training_outputs
    validate_training_outputs(args)
    import torch
    import torch.distributed as dist
    import faulthandler
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)

    from torch.nn.parallel import DistributedDataParallel
    from training.runtime.output_logging import capture_console
    from importlib import import_module

    from training.methods.shield_jev import ShieldJevMethod
    method = ShieldJevMethod(args) if method is None else method
    if args.execution != "ddp": raise ValueError("Shield-Jev 1.0 uses method-native DDP execution")
    execution=import_module("training.runtime.ddp_execution")
    
    from training.data.launch_data import load_launch_data
    from training.runtime.ddp_evaluation import evaluate_distributed, validation_metrics_distributed
    from metrics.metrics import softmax,fit_temperature
    os.environ.setdefault('RANK','0');os.environ.setdefault('WORLD_SIZE','1');os.environ.setdefault('LOCAL_RANK','0')
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK'])
    if (args.resume_training and not hasattr(method, 'training_identity')) or args.checkpoint_archive:
        raise ValueError('Optimizer resume and checkpoint archiving are not supported')
    if args.checkpoint_every < 0: raise ValueError('checkpoint-every must be nonnegative')
    if min(args.accumulation,args.train_batch_size,args.validation_batch_size)<1 or args.validate_every<0:
        raise ValueError('Invalid batch geometry or validation frequency')
    if args.steps!=-1 and args.steps<1: raise ValueError('steps must be positive or -1')
    if args.dry_run:
        if rank==0: prepare_training_run(args, training_method=method.NAME)
        return
    torch.cuda.set_device(local)
    torch.set_num_threads(1)
    if world > 1 or 'MASTER_ADDR' in os.environ:
        dist_init_method = 'env://'
    else:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(('127.0.0.1', 0))
            dist_init_method = f'tcp://127.0.0.1:{probe.getsockname()[1]}'
    dist.init_process_group('gloo',init_method=dist_init_method,rank=rank,world_size=world,timeout=timedelta(hours=6))
    try:
        original_valid=args.valid_data
        if rank!=0: args.valid_data=[]
        print(json.dumps({"event":"load_data_begin","rank":rank,"time":time.time()}),flush=True)
        train,calibration,datasets,counts=getattr(method, 'load_launch_data', load_launch_data)(args)
        print(json.dumps({"event":"load_data_complete","rank":rank,"train":len(train),"calibration":len(calibration),"validation":sum(map(len,datasets.values())),"time":time.time()}),flush=True)
        args.valid_data=original_valid
        validation_payload=[datasets if rank==0 else None]
        print(json.dumps({"event":"validation_broadcast_begin","rank":rank,"time":time.time()}),flush=True)
        dist.broadcast_object_list(validation_payload,src=0)
        print(json.dumps({"event":"validation_broadcast_complete","rank":rank,"time":time.time()}),flush=True)
        datasets=validation_payload[0]
        model_source = getattr(args, 'model_source', None)
        if model_source:
            stage_error = None
            if local == 0:
                try:
                    print(json.dumps({"event": "model_stage_begin", "rank": rank, "source": str(model_source), "destination": str(args.model)}), flush=True)
                    stage_model_directory(model_source, args.model, workers=16)
                    print(json.dumps({"event": "model_stage_complete", "rank": rank, "destination": str(args.model)}), flush=True)
                except Exception as exc:
                    stage_error = f'rank {rank}: {type(exc).__name__}: {exc}'
            stage_errors = [None] * world
            dist.all_gather_object(stage_errors, stage_error)
            failures = [msg for msg in stage_errors if msg]
            if failures:
                raise RuntimeError('Local model staging failed: ' + ' | '.join(failures))
        # Each existing rank checks a disjoint CPU shard; Gloo avoids GPU spinning.
        from transformers import AutoTokenizer
        from training.methods.shield_jev.prompt import filter_context
        tokenizer=AutoTokenizer.from_pretrained(args.model,revision=args.revision,local_files_only=Path(str(args.model)).exists())
        if hasattr(method, 'prepare_validation'):
            method.prepare_validation(datasets, tokenizer)
        def distributed_filter(values,split):
            local_keep,local_skip=filter_context(values[rank::world],tokenizer,args.max_length,f'{split}:rank-{rank}',
                                               encoder=getattr(method, 'encode_input', None))
            local_keep=[rank+i*world for i in local_keep]
            local_skip=[dict(item,index=rank+item['index']*world) for item in local_skip]
            gathered=[None]*world
            dist.all_gather_object(gathered,(local_keep,local_skip))
            return (sorted(i for kept,_ in gathered for i in kept),
                    sorted((item for _,skips in gathered for item in skips),key=lambda x:x['index']))
        indexed_train = getattr(train, 'is_indexed', False)
        keep = None if indexed_train else list(range(len(train)))
        skipped = []
        if method.NAME == 'shield_jev_report' and not indexed_train:
            keep, train_overflow = distributed_filter(train, 'train')
            if train_overflow:
                raise ValueError('Selected Shield-Jev 1.0 inputs exceed context; prepare an explicit data decision: '
                                 + json.dumps(train_overflow[:10]))
        if rank==0: print(json.dumps({'event':'train_context_check_deferred','rows':len(train),'limit':args.max_length}),flush=True)
        cal_keep,cal_skipped=distributed_filter(calibration,'calibration')
        valid_keep={}
        for name,values in datasets.items():
            valid_keep[name],excluded=distributed_filter(values,name)
            skipped.extend(excluded)
        skipped.extend(cal_skipped)
        if not indexed_train:
            train=[train[i] for i in keep]
        calibration=[calibration[i] for i in cal_keep]
        datasets={name:[values[i] for i in valid_keep[name]] for name,values in datasets.items()}
        datasets={name:values for name,values in datasets.items() if values}
        if rank==0:
            print(json.dumps({"event":"context_filter_complete","train_kept":len(train),
                              "skipped":len(skipped),"max_length":args.max_length}),flush=True)
        if skipped and getattr(method, 'strict_context', False):
            raise ValueError('完整输入超过配置上限：' + str(skipped[0]))
        if not train: raise ValueError('No training cases')
        if hasattr(method, 'prepare_data'):
            method.prepare_data(train, tokenizer, rank, world)
        # Concatenate files in declared order; optionally shuffle once with a shared seed.
        if args.shuffle:
            if indexed_train:
                train.shuffle(args.seed)
            else:
                random.Random(args.seed).shuffle(train)
        auto=args.steps==-1
        global_batch=world*args.train_batch_size*args.accumulation
        if hasattr(method, 'policy'):
            global_batch=method.policy.global_batch
        if auto: args.steps=math.ceil(len(train)/global_batch)
        if getattr(args, 'start_step', 0) >= args.steps:
            raise ValueError('Completed checkpoint already reaches the requested training endpoint')
        stop_step = min(args.steps, getattr(args, 'stop_after_step', None) or args.steps)
        if rank==0:
            print(json.dumps({'event':'data_ready','world_size':world,'global_batch':global_batch,
                'train_files':counts,'train_cases':len(train),'steps':args.steps,'stop_step':stop_step,
                'validation_cases':{k:len(v) for k,v in datasets.items()}}),flush=True)
        if args.data_check_only: return
        shared=[None]
        if rank==0:
            prepare_training_run(args, training_method=method.NAME)
            shared[0]=(args.output,args.checkpoint_dir,args.run_id)
        dist.broadcast_object_list(shared,src=0)
        args.output,args.checkpoint_dir,args.run_id=shared[0]
        out=Path(args.output)
        if rank==0:
            out.mkdir(parents=True, exist_ok=True)
            (out/"skipped-context.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in skipped))
            (out/"context-filter-summary.json").write_text(json.dumps({"train_kept":len(train),"skipped":len(skipped),"max_length":args.max_length},indent=2))
        dist.barrier()
        capture_console(out,filename=f'rank-{rank}.log')
        training_backend = os.environ.get('SHIELD_JEV_TRAINING_BACKEND', 'nccl')
        if training_backend not in ('nccl', 'gloo'):
            raise ValueError(f'Unsupported distributed training backend: {training_backend}')
        if training_backend != dist.get_backend():
            dist.destroy_process_group()
            if training_backend == 'nccl':
                try:
                    dist.init_process_group("nccl",init_method=dist_init_method,rank=rank,world_size=world,timeout=timedelta(hours=6),device_id=torch.device(f'cuda:{local}'))
                except TypeError:
                    dist.init_process_group("nccl",init_method=dist_init_method,rank=rank,world_size=world,timeout=timedelta(hours=6))
            else:
                dist.init_process_group(training_backend,init_method=dist_init_method,rank=rank,world_size=world,timeout=timedelta(hours=6))
        if rank == 0:
            print(json.dumps({"event": "training_backend_ready", "backend": training_backend,
                              "world_size": world}), flush=True)
        torch.manual_seed(args.seed);random.seed(args.seed)
        import numpy as np
        np.random.seed(args.seed)
        # Disable Accelerate model sharding: every rank owns exactly its local GPU.
        os.environ.pop('JEV_DEVICE_MAP',None)
        print(json.dumps({"event":"model_load_begin","rank":rank}),flush=True)
        model=method.build_model(f'cuda:{local}')
        loss_model=execution.loss_module(method,model,args)
        ddp=DistributedDataParallel(loss_model,device_ids=[local],output_device=local,broadcast_buffers=False)
        faulthandler.cancel_dump_traceback_later()
        optimizer=method.build_optimizer(model,args)
        if hasattr(method, 'attach_training'):
            method.attach_training(model, ddp, out, rank, f'cuda:{local}')
        evaluation_log=Path(args.evaluation_log) if args.evaluation_log else out/'evaluation.jsonl'
        def validate(step):
            dist.barrier()
            destination=out/'validation'/f'step-{step:06d}'
            if rank==0: destination.mkdir(parents=True,exist_ok=False)
            dist.barrier()
            if hasattr(method, 'validation_metrics'):
                metrics=method.validation_metrics(model, datasets, destination, step)
            else:
                metrics=validation_metrics_distributed(model,datasets,destination,args.validation_metrics,
                                                       args.validation_batch_size,method=method)
            if rank==0:
                if hasattr(method, 'after_validation'):
                    method.after_validation(step, datasets, destination, metrics)
                with evaluation_log.open('a') as handle:
                    handle.write(json.dumps({'step':step,'phase':'before_train' if step==0 else 'during_train',
                                             'datasets':metrics})+'\n')
                print(json.dumps({'event':'validation_complete','step':step,'datasets':metrics}),flush=True)
            dist.barrier()
            ddp.train()
        if rank==0:
            evaluation_log.parent.mkdir(parents=True,exist_ok=True)
            selection = {'validation': {k:[r['id'] for r in v] for k,v in datasets.items()},
                         'calibration': [r['id'] for r in calibration]}
            if indexed_train:
                selection.update(train_manifest=str(train.manifest_path), train_rows=len(train),
                                 shuffle_seed=args.seed if args.shuffle else None)
            else:
                selection['train'] = [r['id'] for r in train]
            (out/'selected-ids.json').write_text(json.dumps(selection))
        scheduler=method.build_scheduler(optimizer,args)
        start_step=getattr(args, 'start_step', 0)
        if args.resume_training:
            from training.runtime.training_state import restore_training_state
            restore_training_state(args.resume_training, optimizer, scheduler, model, method, f'cuda:{local}')
        if args.resume_training and rank == 0:
            archive_uncheckpointed_outputs(out, start_step)
        dist.barrier()
        if args.valid_before_train and not args.resume_training: validate(start_step)
        ddp.train();started=time.monotonic()
        log=(out/'training.jsonl').open('a' if args.resume_training else 'w') if rank==0 else None
        try:
            for step in range(start_step,stop_step):
                loss,count,norm=method.update(ddp,optimizer,scheduler,train,step,rank,world,args,execution,not auto)
                loss_tensor=torch.tensor(loss,device=f'cuda:{local}',dtype=torch.float64)
                if hasattr(method, 'reduce_metric'):
                    method.reduce_metric(loss_tensor)
                else:
                    dist.all_reduce(loss_tensor)
                if rank==0:
                    record={'step':step+1,'loss':loss_tensor.item(),'gradient_norm':norm.item(),
                        'cases':count,'world_size':world,'elapsed_seconds':time.monotonic()-started,
                        'timestamp_unix':time.time(),
                        'learning_rate':optimizer.param_groups[0]['lr'],
                        'rank0_gpu_peak_gib':torch.cuda.max_memory_allocated(local)/(1024**3)}
                    if getattr(method, 'latest_statistics', None) is not None:
                        record['batch_statistics']=method.latest_statistics
                    log.write(json.dumps(record)+'\n');log.flush()
                    print(json.dumps({'event':'training_step',**record}),flush=True)
                kind = checkpoint_kind(step + 1, args, stop_step)
                if kind:
                    dist.barrier()
                    training_state=None
                    if kind == 'full' and hasattr(method, 'training_identity'):
                        from training.runtime.training_state import capture_training_state
                        training_state=capture_training_state(optimizer, scheduler, model, method, step+1, f'cuda:{local}')
                    failure=[None]
                    if rank==0:
                        try:
                            root = (
                                Path(args.checkpoint_dir)
                                if args.checkpoint_dir
                                else out / 'training-checkpoints'
                            ) if kind == 'full' else out / 'inference-checkpoints'
                            destination = root / f'step-{step+1:06d}'
                            # Disk-quota guard: skip multi-GB optimizer state if free space is below threshold
                            import shutil
                            min_free_gb = float(os.environ.get('SHIELD_JEV_MIN_FREE_GB', '30'))
                            probe_dir = root if root.exists() else out
                            try:
                                free_gb = shutil.disk_usage(probe_dir).free / (1024 ** 3)
                            except OSError:
                                free_gb = float('inf')
                            if training_state is not None and free_gb < min_free_gb:
                                print(json.dumps({'event':'disk_guard_skip_optimizer_state','step':step+1,
                                    'free_gb':round(free_gb,2),'threshold_gb':min_free_gb}),flush=True)
                                training_state = None
                            save_checkpoint(model,destination,step+1,training_state)
                            # Rolling cleanup: keep training_state.pt only on the latest checkpoint
                            if kind == 'full' and root.is_dir():
                                for old_dir in sorted(root.glob('step-*')):
                                    if old_dir != destination:
                                        old_ts = old_dir / 'training_state.pt'
                                        if old_ts.is_file():
                                            try:
                                                old_ts.unlink()
                                            except OSError:
                                                pass
                            print(json.dumps({'event':'checkpoint_saved','step':step+1,'checkpoint':str(destination)}),flush=True)
                        except Exception as error:
                            failure[0]=f'{type(error).__name__}: {error}'
                    dist.broadcast_object_list(failure,src=0)
                    if failure[0]:raise RuntimeError('Checkpoint save failed: '+failure[0])
                if args.validate_every and ((step+1)%args.validate_every==0 or step+1==stop_step):
                    validate(step+1)
        finally:
            if log: log.close()
        dist.barrier()
        if stop_step < args.steps:
            if rank == 0:
                (out/'summary.json').write_text(json.dumps({'status':'stopped_at_requested_step',
                    'completed_steps':stop_step,'target_steps':args.steps,
                    'checkpoint':str((Path(args.checkpoint_dir) if args.checkpoint_dir else out/'training-checkpoints')/f'step-{stop_step:06d}')},indent=2))
                print(json.dumps({'event':'stopped_at_requested_step','step':stop_step,
                                  'target_steps':args.steps}),flush=True)
            return
        calibration_evaluator = getattr(method, 'evaluate_calibration', evaluate_distributed)
        calibration_values=calibration_evaluator(model,calibration,out/'calibration.jsonl',
                                                args.validation_batch_size) if calibration else []
        if rank==0:
            final=Path(args.checkpoint_dir)/'final'
            if final.exists(): raise ValueError('Final checkpoint already exists')
            model.save(final)
            if hasattr(method, 'training_identity'):
                (final/'checkpoint.json').write_text(json.dumps({'step':args.steps,'method':model.method,
                    'kind':'inference_weights','optimizer_state':False,'training_complete':True}))
            temperature=1.0
            if calibration:
                values=calibration_values
                categorical=[r for r in values if r['kind']!='multi-choice']
                temperature=fit_temperature([r['logits'] for r in categorical],[r['target'] for r in categorical]) if categorical else 1.0
            (final/'temperature.json').write_text(json.dumps({'temperature':temperature,'multi_choice_temperature':1.0,'n':len(categorical) if calibration else 0,'split':'calibration'}))
            (out/'summary.json').write_text(json.dumps({'status':'complete','world_size':world,
                'global_batch':global_batch,'steps':args.steps,'training_cases_selected':len(train),
                'checkpoint':str(final)},indent=2))
            # Auto-reclaim optimizer states once training is complete and final weights are saved
            ckpt_root = Path(args.checkpoint_dir) if args.checkpoint_dir else out / 'training-checkpoints'
            if ckpt_root.is_dir():
                for old_ts in ckpt_root.glob('step-*/training_state.pt'):
                    try:
                        old_ts.unlink()
                    except OSError:
                        pass
            print(json.dumps({'event':'complete','checkpoint':str(final)}),flush=True)
        dist.barrier()
    finally:
        if 'train' in locals() and hasattr(train, 'close'):
            train.close()
        if hasattr(method, 'close'):
            method.close()
        import sys, traceback
        if sys.exc_info()[0] is not None:
            traceback.print_exc()
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(1)  # Let torchrun terminate peers; collective cleanup can deadlock.
        dist.destroy_process_group()

def main(argv=None):
    from training.trainers.shield_jev.train import main as train_main
    train_main(argv)

if __name__=='__main__':
    main()
