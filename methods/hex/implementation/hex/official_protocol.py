import torch

def use_fds(epoch):
    return epoch < 50

def init_moments(model, device):
    c=len(model.FDS); b=model.FDS[0].bucket_num; d=model.FDS[0].feature_dim
    return (torch.zeros(c,b,dtype=torch.long,device=device),
            torch.zeros(c,b,d,device=device), torch.zeros(c,b,d,device=device))

@torch.no_grad()
def accumulate_moments(moments, features, labels):
    count,sums,sumsq=moments
    x=features.detach().float()
    for j in range(count.shape[0]):
        y=labels[:,j].detach().float().clamp(0,1)
        idx=(y*count.shape[1]).long().clamp(0,count.shape[1]-1)
        count[j].index_add_(0,idx,torch.ones_like(idx))
        sums[j].index_add_(0,idx,x)
        sumsq[j].index_add_(0,idx,x*x)

@torch.no_grad()
def finish_epoch(model,moments,epoch):
    for j,fds in enumerate(model.FDS):
        fds.update_running_stats_from_moments(*(v[j] for v in moments),epoch)
        fds.update_last_epoch_stats(epoch+1)
