"""Untransformed LABS merit factor (IOH-PBO F18 formula), maximizing."""
import torch
from .qubo import validate_solutions


class LABS:
    alphabet_size = 2
    maximize = True

    def __init__(self, n):
        if type(n) is not int or n < 2:
            raise ValueError('LABS requires n >= 2')
        self.dimension = n
        self.instance_id = f'labs-n{n}'
        self.instance_metadata = dict(source='analytic',formula='n^2/(2*sum(C_k^2)), k=1..n-1',
            encoding='s=2*x-1',normalization='merit-factor',ioh_pbo_function=18,
            instance_transform='none')

    @torch.no_grad()
    def evaluate(self, X):
        validate_solutions(X,self.dimension,2)
        if not len(X):
            return torch.empty(0,dtype=torch.double,device=X.device)
        spins = 2*X.double()-1
        # Zero padding avoids circular autocorrelation; integer sums are recovered by rounding.
        spectrum = torch.fft.rfft(spins,n=2*self.dimension,dim=1)
        correlation = torch.fft.irfft(spectrum.conj()*spectrum,n=2*self.dimension,dim=1)
        energy = correlation[:,1:self.dimension].round().square().sum(1)
        return self.dimension**2/(2*energy)
