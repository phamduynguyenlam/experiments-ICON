import torch


@torch.no_grad()
def target_weights(log_prior, log_behavior, mean, variance, previous_tau, quantile):
    """Detached self-normalized importance weights on a frozen candidate panel."""
    if not all(torch.isfinite(t).all() for t in (log_prior, log_behavior, mean, variance)):
        raise FloatingPointError('Invalid CbAS panel predictions or joint log densities')
    tau = max(previous_tau, torch.quantile(mean.double(), quantile).item())
    log_pi = torch.special.log_ndtr((mean.double()-tau)/variance.double().clamp_min(1e-6).sqrt())
    logs = log_prior.double()-log_behavior.double()+log_pi
    if torch.isnan(logs).any() or torch.isposinf(logs).any() or not torch.isfinite(logs).any():
        raise FloatingPointError('CbAS has no valid finite importance weights')
    weights = logs.softmax(0)
    return weights, tau, log_pi.exp()


def fit_search(search, X, weights, *, steps=50, lr=.001, grad_clip=10.):
    X, weights = X.detach(), weights.detach()
    optimizer = torch.optim.Adam(search.parameters(), lr=lr)
    for _ in range(steps):
        loss = -(weights*search.log_prob(X)).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite CbAS weighted joint NLL')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(search.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
    return float(loss.detach())


def fit_prior(search, X, args):
    optimizer = torch.optim.AdamW(search.parameters(), lr=args.lr, weight_decay=args.prior_weight_decay)
    for _ in range(args.prior_steps):
        indices = torch.randint(len(X), (args.prior_batch_size,), device=X.device)
        loss = -search.log_prob(X[indices]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(search.parameters(), args.grad_clip, error_if_nonfinite=True)
        optimizer.step()
