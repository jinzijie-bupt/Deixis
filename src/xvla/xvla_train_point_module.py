import argparse, functools, hashlib, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import xvla_dataset as xd
import xvla_point_module as XBM
import xvla_point_module_data as XB

FLAG = Path(os.environ.get('DEIXIS_WORK_ROOT', '.')) / 'pause.json'
WRAP_CLASSES = {'TransformerBlock', 'Florence2EncoderLayer', 'SpatialBlock', 'ChannelBlock'}
COPY_SKIP = {'model.safetensors', '.gitattributes', '.cache', 'README.md'}


def authorized():
    if not FLAG.exists():
        return True
    try:
        return json.loads(FLAG.read_text()).get('status') == 'authorized'
    except Exception:
        return False


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['full', 'lora'], required=True)
    p.add_argument('--model_dir', default=xd.MODEL_DIR)
    p.add_argument('--out', required=True)

    p.add_argument('--data', action='append', default=[], help='DIR[@WEIGHT[@MAX_EPISODES]] (repeatable)')
    p.add_argument('--filter', action='append', default=[], help='index field filter key=v1|v2 (repeatable)')
    p.add_argument('--combos', default=None, help='splits.json:train_cross+native or json list of [source,target]')
    p.add_argument('--initials', default=None, help='e.g. 10-39; 40-49 always excluded')
    p.add_argument('--include_failures', action='store_true')
    p.add_argument('--label_source', default='auto', choices=['auto', 'absolute', 'delta', 'state'])
    p.add_argument('--synthetic', action='store_true', help='random shape-correct data (memory dryrun only)')
    p.add_argument('--num_workers', type=int, default=6)
    p.add_argument('--pool', type=int, default=4)
    p.add_argument('--uses_per_frame', type=float, default=0.5)
    p.add_argument('--color_jitter', type=float, default=0.2)

    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--batch_size', type=int, default=8, help='per-GPU micro batch')
    p.add_argument('--grad_accum', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument(
        '--lr_coef', type=float, default=0.1, help='multiplier for vlm and soft prompts (official learning_coef)'
    )
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--betas', type=float, nargs=2, default=(0.9, 0.95))
    p.add_argument('--max_grad_norm', type=float, default=1.0)
    p.add_argument('--freeze_steps', type=int, default=0)
    p.add_argument('--warmup_steps', type=int, default=500)
    p.add_argument('--no_cosine', action='store_true')
    p.add_argument('--min_lr_ratio', type=float, default=0.1)
    p.add_argument('--freeze', choices=['none', 'vision', 'vlm'], default='none')
    p.add_argument('--no_grad_ckpt', action='store_true')
    p.add_argument('--sam_rho', type=float, default=0.0, help='>0 enables SAM (two forward/backward passes per step)')
    p.add_argument('--lora_r', type=int, default=8)
    p.add_argument('--lora_alpha', type=int, default=16)

    p.add_argument('--save_every', type=int, default=0, help='0 = only final')
    p.add_argument('--log_every', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--mem_cap_mib', type=int, default=15500, help='torch allocator cap per process')
    p.add_argument('--owned_cap_mib', type=int, default=17000, help='abort if nvidia-smi usage of this process exceeds')
    p.add_argument('--resume_every', type=int, default=0, help='save resume state every N steps (0 = off)')
    p.add_argument('--window_stop', action='store_true', help='save + exit 3 at the stop request')
    p.add_argument('--stop_margin_s', type=int, default=480, help='seconds before the soft stop to stop')

    p.add_argument('--point_module_mode', choices=['off', 'hard', 'soft', 'oracle'], required=True)
    p.add_argument('--ptr_type', choices=['equiv', 'reg'], default='equiv')
    p.add_argument('--mr', type=int, choices=[0, 1], default=1)
    p.add_argument('--lam_ptr', type=float, default=1.0)
    p.add_argument('--lam_mr', type=float, default=1.0)
    p.add_argument(
        '--ptr_readout',
        choices=['peak', 'global'],
        default='peak',
        help='equiv pointer readout (peak = 3x3 window soft-argmax, default)',
    )
    return p.parse_args(argv)


def clean_name(n):
    for s in ('_fsdp_wrapped_module.', '_checkpoint_wrapped_module.'):
        n = n.replace(s, '')
    for s in ('module.', 'base_model.model.', 'xvla.'):
        if n.startswith(s):
            n = n[len(s) :]
    return n


def group_of(name):
    n = clean_name(name)
    if n.startswith('point_module.'):
        return 'point_module'
    if n.startswith('vlm.'):
        return 'vlm'
    if n.startswith('transformer.soft_prompt_hub'):
        return 'soft_prompts'
    if n.startswith('transformer.action_encoder') or n.startswith('transformer.action_decoder'):
        return 'action_heads'
    return 'transformer_core'


def lr_for(group, step, a):
    base = a.lr * (a.lr_coef if group in ('vlm', 'soft_prompts') else 1.0)
    if step < a.freeze_steps:
        return base if group in ('soft_prompts', 'action_heads') else 0.0
    prog = step - a.freeze_steps
    if prog < a.warmup_steps:
        return base * prog / max(1, a.warmup_steps)
    if a.no_cosine:
        return base
    remain = max(1, a.steps - (a.freeze_steps + a.warmup_steps))
    r = 0.5 * (1 + math.cos(math.pi * min(1.0, (prog - a.warmup_steps) / remain)))
    return base * (a.min_lr_ratio + (1 - a.min_lr_ratio) * r)


def owned_mib(pid):
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            text=True,
            timeout=20,
        )
        return sum(float(b) for a, b in (l.split(',') for l in out.splitlines() if l.strip()) if int(a) == pid)
    except Exception:
        return -1.0


def copy_model_files(src, dst):
    for f in Path(src).iterdir():
        if f.name in COPY_SKIP or f.is_dir():
            continue
        shutil.copy2(f, Path(dst) / f.name)


def save_full_state_dict(sd, model_dir, out_dir, extra=None):

    from safetensors import safe_open
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + '.tmp')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with safe_open(str(Path(model_dir) / 'model.safetensors'), 'pt') as f:
        keys = list(f.keys())
    sd = {clean_name(k): v for k, v in sd.items()}
    missing = [k for k in keys if k not in sd]
    if missing:
        raise RuntimeError(f'state dict lacks {len(missing)} released keys, e.g. {missing[:5]}')
    tensors = {k: sd[k].detach().to('cpu', torch.float32).contiguous().clone() for k in keys}
    save_file(tensors, str(tmp / 'model.safetensors'), metadata={'format': 'pt'})
    copy_model_files(model_dir, tmp)
    (tmp / 'train_checkpoint.json').write_text(
        json.dumps(dict(extra or {}, n_tensors=len(tensors), unused_state_keys=len(set(sd) - set(keys))), indent=1)
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)


def file_sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    a = get_args()
    distributed = 'RANK' in os.environ
    if distributed:
        dist.init_process_group('nccl')
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ['LOCAL_RANK'])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    dev = torch.device('cuda', local)
    total = torch.cuda.get_device_properties(dev).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_cap_mib / total), dev)
    out = Path(a.out)
    log = None
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        log = (out / 'metrics.jsonl').open('a')
    if not authorized():
        raise SystemExit('GPU pause flag not authorized; refusing to start')
    torch.manual_seed(a.seed * 100 + rank)

    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(
        a.model_dir,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation='eager',
    )
    processor = AutoProcessor.from_pretrained(a.model_dir, trust_remote_code=True, local_files_only=True)
    if a.freeze != 'none':
        prefix = 'vlm.vision_tower.' if a.freeze == 'vision' else 'vlm.'
        for n, p_ in model.named_parameters():
            if n.startswith(prefix):
                p_.requires_grad_(False)

    assert a.mode == 'full', 'POINT trainer: full fine-tuning only (P_HELD_PLACEMENTS recipe)'
    bcfg = XBM.make_config(
        point_module_mode=a.point_module_mode,
        ptr_type=a.ptr_type,
        mr=a.mr,
        lam_ptr=a.lam_ptr,
        lam_mr=a.lam_mr,
        readout=a.ptr_readout,
    )
    model = (
        XBM.PointXVLA(model, bcfg, processor.tokenizer, XB.query_texts())
        if a.point_module_mode != 'off'
        else XBM.PointXVLA(model, bcfg)
    )

    if not a.no_grad_ckpt:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            apply_activation_checkpointing,
            checkpoint_wrapper,
            CheckpointImpl,
        )

        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda m: type(m).__name__ in WRAP_CLASSES,
        )

    n_total = sum(p_.numel() for p_ in model.parameters())
    n_train = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
    assert n_total <= 4_000_000_000 and n_train == n_total, "single-GPU full-finetune parameter constraint"
    group_sizes = {}
    for n, p_ in model.named_parameters():
        if p_.requires_grad:
            group_sizes[group_of(n)] = group_sizes.get(group_of(n), 0) + p_.numel()
    if a.mode == 'full':
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, BackwardPrefetch
        from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

        if not distributed:
            dist.init_process_group(
                'nccl', init_method='tcp://localhost:%d' % (29600 + os.getpid() % 1000), rank=0, world_size=1
            )
            distributed = True
        policy = functools.partial(lambda_auto_wrap_policy, lambda_fn=lambda m: type(m).__name__ in WRAP_CLASSES)
        model = FSDP(
            model,
            auto_wrap_policy=policy,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=dev,
            use_orig_params=True,
            limit_all_gathers=True,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        )
    else:
        model = model.to(dev)
        if distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], find_unused_parameters=True)

    groups = {}
    for n, p_ in model.named_parameters():
        if p_.requires_grad:
            groups.setdefault(group_of(n), []).append(p_)
    optim = torch.optim.AdamW(
        [{'name': g, 'params': ps, 'lr': 0.0} for g, ps in groups.items()],
        betas=tuple(a.betas),
        weight_decay=a.weight_decay,
    )

    import resume_util as HR

    resume_step = HR.peek(a.out) if (a.resume_every or a.window_stop) else 0

    if a.synthetic:
        stream, sources = xd.SyntheticStream(), []
        nw = 0
    else:
        combos = xd.load_combos(a.combos)
        sources = xd.build_sources(
            a.data,
            [xd.parse_filter(f) for f in a.filter],
            combos,
            not a.include_failures,
            xd.parse_initials(a.initials),
            a.seed,
        )
        stream = XB.PointMixtureStream(
            sources,
            XB.Policy(),
            rank,
            world,
            HR.stream_seed(a.seed, resume_step),
            a.pool,
            a.uses_per_frame,
            a.label_source,
            a.color_jitter,
            a.model_dir,
        )
        nw = a.num_workers
    loader = torch.utils.data.DataLoader(
        stream,
        batch_size=a.batch_size,
        num_workers=nw,
        collate_fn=XB.collate,
        pin_memory=True,
        persistent_workers=nw > 0,
        prefetch_factor=4 if nw else None,
    )
    if rank == 0:
        meta = dict(
            args=vars(a),
            world_size=world,
            global_batch=a.batch_size * a.grad_accum * world,
            n_params=n_total,
            n_trainable_params=n_train,
            groups=group_sizes,
            sources=[
                {k: v for k, v in s.items() if k != 'entries'} | {'n_selected': len(s['entries'])} for s in sources
            ],
            code_sha256={
                f: file_sha(Path(__file__).parent / f)
                for f in (
                    'xvla_train.py',
                    'xvla_dataset.py',
                    'xvla_train_fsdp.py',
                    'resume_util.py',
                    'xvla_train_point_module.py',
                    'xvla_point_module.py',
                    'xvla_point_module_data.py',
                )
            },
            point_module_config=bcfg,
            model_dir=a.model_dir,
            torch=torch.__version__,
            started=time.time(),
        )
        (out / ('run_meta.json' if not resume_step else f'run_meta_resume{resume_step}.json')).write_text(
            json.dumps(meta, indent=1)
        )
        print(
            json.dumps(
                {k: meta[k] for k in ('world_size', 'global_batch', 'n_params', 'n_trainable_params', 'groups')}
            ),
            flush=True,
        )

    def save(tag):
        d = out / tag
        info = dict(step=step, tag=tag, mode=a.mode, args=vars(a), time=time.time())
        if a.mode == 'full':
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig

            with FSDP.state_dict_type(
                model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            ):
                sd = model.state_dict()
            if rank == 0:
                base_sd, heads_sd = XBM.split_state_dict(sd)
                save_full_state_dict(
                    {'xvla.' + k: v for k, v in base_sd.items()}, a.model_dir, d, dict(info, point_module_config=bcfg)
                )
                XBM.save_heads(heads_sd, bcfg, d)
            del sd
        elif rank == 0:
            m = model.module if hasattr(model, 'module') else model
            tmp = d.with_name(d.name + '.tmp')
            if tmp.exists():
                shutil.rmtree(tmp)
            m.save_pretrained(str(tmp))
            (tmp / 'train_checkpoint.json').write_text(json.dumps(dict(info, base_model=a.model_dir), indent=1))
            if d.exists():
                shutil.rmtree(d)
            tmp.rename(d)
        if distributed:
            dist.barrier()
        if rank == 0:
            print(f'saved {d}', flush=True)

    model.train()
    it = iter(loader)
    step, t_last, data_wait, acc = 0, time.time(), 0.0, {}
    if resume_step:
        step = HR.load(model, optim, a.out, dev, defer_rng=HR.EXACT)
        if HR.EXACT:
            for _ in range(step * a.grad_accum):
                next(it)
            HR.restore_rng(dev)
    peak_owned = 0.0
    stop_reason = None
    params = [p_ for ps in groups.values() for p_ in ps]

    def fwd_bwd(inputs):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ld = model(**inputs)
        loss = sum(v for k, v in ld.items() if not k.startswith('m_'))
        (loss / a.grad_accum).backward()
        return ld, loss

    def global_grad_norm():

        sq = torch.zeros((), device=dev, dtype=torch.float32)
        for p_ in params:
            if p_.grad is not None and p_.grad.numel():
                sq += p_.grad.detach().float().pow(2).sum()
        if a.mode == 'full' and distributed:
            dist.all_reduce(sq)
        return sq.sqrt()

    while step < a.steps:
        for g in optim.param_groups:
            g['lr'] = lr_for(g['name'], step, a)
        batches = []
        rng_state = torch.cuda.get_rng_state(dev) if a.sam_rho > 0 else None
        for micro in range(a.grad_accum):
            t0 = time.time()
            batch = next(it)
            data_wait += time.time() - t0
            lang = processor.encode_language(batch.pop('language_instruction'))
            inputs = {k: v.to(dev, non_blocking=True) for k, v in {**batch, **lang}.items()}
            if a.sam_rho > 0:
                batches.append(inputs)
            ld, loss = fwd_bwd(inputs)
            for k, v in ld.items():
                acc[k] = acc.get(k, 0.0) + float(v.detach()) / a.grad_accum
            acc['loss_total'] = acc.get('loss_total', 0.0) + float(loss.detach()) / a.grad_accum
        if a.sam_rho > 0:
            gnorm1 = global_grad_norm()
            if step == 0:
                ref = (
                    model.clip_grad_norm_(float('inf'))
                    if a.mode == 'full'
                    else torch.nn.utils.clip_grad_norm_(params, float('inf'))
                )
                if rank == 0:
                    print(json.dumps({'sam_norm_check': {'ours': float(gnorm1), 'reference': float(ref)}}), flush=True)
            scale = a.sam_rho / (gnorm1 + 1e-12)
            eps = []
            with torch.no_grad():
                for p_ in params:
                    if p_.grad is None or not p_.grad.numel():
                        eps.append(None)
                        continue
                    e = p_.grad.detach().to(p_.dtype) * scale.to(p_.dtype)
                    p_.add_(e)
                    eps.append(e)
            optim.zero_grad(set_to_none=True)
            torch.cuda.set_rng_state(rng_state, dev)
            for inputs in batches:
                ld2, loss2 = fwd_bwd(inputs)
                acc['sam_perturbed_loss_total'] = (
                    acc.get('sam_perturbed_loss_total', 0.0) + float(loss2.detach()) / a.grad_accum
                )
            acc['sam_grad_norm_at_w'] = acc.get('sam_grad_norm_at_w', 0.0) + float(gnorm1)
            with torch.no_grad():
                for p_, e in zip(params, eps):
                    if e is not None:
                        p_.sub_(e)
            del eps, batches
        if a.mode == 'full':
            gn = model.clip_grad_norm_(a.max_grad_norm)
        else:
            gn = torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
        optim.step()
        optim.zero_grad(set_to_none=True)
        step += 1
        if step % a.log_every == 0 or step == a.steps:
            torch.cuda.synchronize()
            dt = (time.time() - t_last) / a.log_every
            own = owned_mib(os.getpid())
            vals = torch.tensor(
                [acc.get(k, 0.0) / a.log_every for k in sorted(acc)]
                + [torch.cuda.max_memory_allocated(dev) / 2**20, torch.cuda.max_memory_reserved(dev) / 2**20, own],
                device=dev,
            )
            if distributed:
                lossv = vals[:-3].clone()
                dist.all_reduce(lossv)
                lossv /= world
                memv = vals[-3:].clone()
                dist.all_reduce(memv, op=dist.ReduceOp.MAX)
            else:
                lossv, memv = vals[:-3], vals[-3:]
            peak_owned = max(peak_owned, float(memv[2]))
            if rank == 0:
                rec = dict(
                    step=step,
                    **{k: float(v) for k, v in zip(sorted(acc), lossv.tolist())},
                    grad_norm=float(gn),
                    lr={g['name']: g['lr'] for g in optim.param_groups},
                    sec_per_step=dt,
                    samples_per_sec=a.batch_size * a.grad_accum * world / dt,
                    data_wait_sec_per_step=data_wait / a.log_every,
                    max_alloc_mib=float(memv[0]),
                    max_reserved_mib=float(memv[1]),
                    nvsmi_owned_mib_max_rank=float(memv[2]),
                    wall=time.time(),
                )
                log.write(json.dumps(rec) + '\n')
                log.flush()
                print(
                    json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k != 'lr'}),
                    flush=True,
                )
            acc, data_wait, t_last = {}, 0.0, time.time()
            if float(memv[2]) > a.owned_cap_mib:
                stop_reason = f'owned memory {float(memv[2]):.0f} MiB > cap {a.owned_cap_mib}'
        if a.resume_every and step % a.resume_every == 0 and step < a.steps:
            HR.save(model, optim, step, a.out, dev)
        if a.window_stop and step % 20 == 0 and step < a.steps and HR.window_low(a.stop_margin_s):
            HR.save(model, optim, step, a.out, dev)
            HR.window_exit(a.out, step)
        if step % 20 == 0 or stop_reason:
            flag = torch.tensor([0 if (authorized() and not stop_reason) else 1], device=dev)
            if distributed:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if int(flag) and not stop_reason:
                stop_reason = 'pause flag set'
            if int(flag):
                if stop_reason.startswith('pause'):
                    save(f'ckpt-{step}-paused')
                break
        if a.save_every and step % a.save_every == 0 and step < a.steps:
            save(f'ckpt-{step}')
    if not stop_reason:
        save('final')
    if rank == 0:
        (out / 'run_end.json').write_text(
            json.dumps(
                dict(
                    step=step, stop_reason=stop_reason, peak_nvsmi_owned_mib_any_rank=peak_owned, finished=time.time()
                ),
                indent=1,
            )
        )
    if rank == 0 and not stop_reason:
        HR.cleanup(a.out)
    if distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
