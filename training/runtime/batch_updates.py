def backward_update(ddp, batches, global_count, token_count):
    import torch
    import torch.distributed as dist
    from contextlib import nullcontext

    if global_count < 1:
        raise ValueError('全局更新必须包含实际记录')
    parameter = next(ddp.parameters())
    count = torch.tensor(len(batches), device=parameter.device, dtype=torch.int64)
    dist.all_reduce(count, op=dist.ReduceOp.MAX)
    updates = int(count.item())
    if updates < 1:
        raise ValueError('全部设备的微批次均为空')
    loss_sum, tokens = 0.0, 0
    for index in range(updates):
        rows = batches[index] if index < len(batches) else []
        context = ddp.no_sync() if index + 1 < updates else nullcontext()
        with context:
            loss = ddp(rows)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('训练损失出现非有限值')
            weighted = loss * (len(rows) * dist.get_world_size() / global_count)
            weighted.backward()
        loss_sum += loss.detach().item() * len(rows)
        if rows:
            tokens += token_count()
    return loss_sum, tokens
