"""batched execution plugin: cross-case candidate batches."""
def loss_module(method,model,args):
    if method.NAME in ('v1_ce','v2_multichoice'):
        from training.batching.pointer import loss_module as pointer_loss
        return pointer_loss(method,model,args,'batched')
    from training.batching.packed import packed_loss_module
    return packed_loss_module(model,args.brier_weight,args.batch_token_budget,objective=method.loss)
def backward(ddp,rows,step,rank,world,args,cycle):
    if getattr(ddp.module,"pointer_records",False):
        from training.runtime.ddp_execution import backward as execute
        return execute(ddp,rows,step,rank,world,args,cycle)
    from training.batching.packed import prepare_rows
    from training.runtime.ddp_batches import rank_micro_indices
    from training.runtime.ddp_execution import backward as execute
    selected={}
    for micro in range(args.accumulation):
        for i in rank_micro_indices(step,micro,rank,world,args.train_batch_size,args.accumulation,len(rows),cycle):selected[i]=rows[i]
    prepared=dict(zip(selected,prepare_rows(list(selected.values()),ddp.module.scorer.tokenizer,args.max_length)))
    class LocalRows:
        def __len__(self):return len(rows)
        def __getitem__(self,i):
            if isinstance(i,slice):return prepare_rows(rows[i],ddp.module.scorer.tokenizer,args.max_length)
            return prepared[i]
    return execute(ddp,LocalRows(),step,rank,world,args,cycle)
