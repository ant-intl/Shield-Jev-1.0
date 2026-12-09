"""Exact DDP execution, independent of the method objective."""
def loss_module(method,model,args):return method.loss_module(model)
def backward(ddp,rows,step,rank,world,args,cycle):
    from training.runtime.ddp_batches import backward_update
    assignment = getattr(args, "batch_assignment", "original")
    plan_kwargs = {}
    if assignment == "paired-length-balanced":
        if getattr(args, "planned_max_batch_size", None) is not None:
            plan_kwargs["max_pack_rows"] = int(args.planned_max_batch_size)
        if getattr(args, "batch_token_budget", None) is not None:
            plan_kwargs["pack_token_budget"] = int(args.batch_token_budget)
        if getattr(args, "max_padding_ratio", None) is not None:
            plan_kwargs["max_padding_ratio"] = float(args.max_padding_ratio)
        rt = int(getattr(args, "read_twice_max_tokens", 0) or 0)
        if rt > 0:
            plan_kwargs["read_twice_max_tokens"] = rt
            plan_kwargs["max_length"] = int(getattr(args, "max_length", 16384))
    return backward_update(ddp,rows,step,rank,world,args.train_batch_size,args.accumulation,
                           cycle=cycle, assignment=assignment, **plan_kwargs)
