"""Conditional generative forecast heads on the same causal scene reconstructor.

These are compact head-family comparisons, not reproductions of Trajectron++ or
a published scene diffusion system. ``forward`` never reads labels, even while
training. Supervised posterior/noising paths exist only in training_objective.
Samples are unranked; their mean is the declared point forecast. No calibrated
trajectory likelihood or mode probability is claimed.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from .attention import SceneAttention


def fixed_noise(batch, tail_shape, salt=0):
    """Per-example CPU noise bank, invariant to batch size/order/device.

    The final runner supplies hash seeds of model, fit seed, scenario, target,
    and gap. A zero-seeded shared bank is the deterministic no-ID fallback.
    """
    reference=batch['target']
    seeds=batch.get('sample_seed',torch.zeros(len(reference),dtype=torch.long))
    chunks=[]
    for seed in seeds.detach().cpu().tolist():
        generator=torch.Generator(device='cpu').manual_seed((int(seed)+salt)%(2**63-1))
        chunks.append(torch.randn(tail_shape,generator=generator,dtype=torch.float32))
    return torch.stack(chunks).to(device=reference.device,dtype=reference.dtype)


def gap_loss(output,batch):
    errors=(output['reconstruction']-batch['reconstruction']).square().sum(-1)
    mask=batch['reconstruction_valid'].to(errors.dtype)
    return (errors*mask).sum()/mask.sum().clamp_min(1)


class GenerativeBase(nn.Module):
    ranked_modes=False
    forecast_scale_m=10.

    def __init__(self,hidden=48,modes=6):
        super().__init__()
        self.hidden,self.modes=hidden,modes
        self.encoder=SceneAttention(hidden=hidden,modes=modes)
        self.context_size=3*hidden+4

    def pack(self,encoded,trajectories):
        result=dict(encoded)
        result.update(trajectories=trajectories,
            logits=trajectories.new_zeros(len(trajectories),self.modes),
            point_trajectory=trajectories.mean(1))
        return result


class ConditionalVAE(GenerativeBase):
    """Conditional diagonal-Gaussian latent16, normalized residual beta-VAE loss.

    The surrogate uses per-coordinate normalized forecast MSE, per-latent KL
    mean, and gap MSE in m². Beta ramps to .01 over5epochs. This weighting is
    explicitly a beta-VAE surrogate, not an exact calibrated ELBO.
    """
    def __init__(self,hidden=48,modes=6,latent=16):
        super().__init__(hidden,modes)
        self.name='conditional_vae';self.latent=latent;self.beta=.01
        c=self.context_size
        self.prior=nn.Sequential(nn.LayerNorm(c),nn.Linear(c,2*hidden),nn.SiLU(),nn.Linear(2*hidden,2*latent))
        self.posterior=nn.Sequential(nn.Linear(c+60,2*hidden),nn.SiLU(),nn.Linear(2*hidden,2*latent))
        self.decoder=nn.Sequential(nn.Linear(c+latent,2*hidden),nn.SiLU(),nn.Linear(2*hidden,60))
        nn.init.normal_(self.decoder[-1].weight,std=.002);nn.init.zeros_(self.decoder[-1].bias)

    def set_training_progress(self,epoch,total_epochs):
        self.beta=.01*min(float(epoch)/5.,1.)

    @staticmethod
    def gaussian(raw):
        mu,logvar=raw.chunk(2,-1)
        return mu,logvar.clamp(-6,3)

    def forward(self,batch):
        encoded=self.encoder(batch);c=encoded['decoder_context']
        mu,logvar=self.gaussian(self.prior(c))
        eps=fixed_noise(batch,(self.modes,self.latent),salt=75501)
        z=mu[:,None]+torch.exp(.5*logvar[:,None])*eps
        c_modes=c[:,None].expand(-1,self.modes,-1)
        residual=self.decoder(torch.cat((c_modes,z),-1)).reshape(-1,self.modes,30,2)
        trajectories=encoded['baseline_trajectory'][:,None]+self.forecast_scale_m*residual
        return self.pack(encoded,trajectories)

    def training_objective(self,batch):
        encoded=self.encoder(batch);c=encoded['decoder_context']
        normalized=(batch['future']-encoded['baseline_trajectory'])/self.forecast_scale_m
        p_mu,p_lv=self.gaussian(self.prior(c))
        q_mu,q_lv=self.gaussian(self.posterior(torch.cat((c,normalized.flatten(1)),-1)))
        z=q_mu+torch.exp(.5*q_lv)*torch.randn_like(q_mu)
        prediction=self.decoder(torch.cat((c,z),-1)).reshape(-1,30,2)
        future=(prediction-normalized).square().mean()
        kl=.5*(p_lv-q_lv+(torch.exp(q_lv)+(q_mu-p_mu).square())/torch.exp(p_lv)-1).mean()
        gap=gap_loss(encoded,batch)
        loss=future+self.beta*kl+gap
        return loss,{'future_normalized_mse':future.detach(),'kl_per_dimension':kl.detach(),
                     'beta':loss.new_tensor(self.beta),'gap_mse':gap.detach()}


class TrajectoryDiffusion(GenerativeBase):
    """Cosine32-step epsilon diffusion of a normalized30x2 residual trajectory.

    Training samples one noising level. Evaluation uses a deterministic DDIM
    reverse chain (eta0) starting from Gaussian noise. All32steps are used and
    the terminal alpha_bar is below1e-3. Six samples remain unranked.
    """
    def __init__(self,hidden=48,modes=6,steps=32):
        super().__init__(hidden,modes)
        self.name='trajectory_diffusion';self.steps=steps
        x=torch.linspace(0,steps,steps+1,dtype=torch.float64)/steps
        curve=torch.cos((x+.008)/1.008*math.pi/2).square()
        curve=curve/curve[0]
        betas=(1-curve[1:]/curve[:-1]).clamp(1e-6,.999).float()
        self.register_buffer('alpha_bar',torch.cumprod(1-betas,0))
        self.context_projection=nn.Sequential(nn.LayerNorm(self.context_size),nn.Linear(self.context_size,2*hidden),nn.SiLU())
        self.denoiser=nn.Sequential(nn.Linear(60+2*hidden+16,4*hidden),nn.SiLU(),
            nn.Linear(4*hidden,4*hidden),nn.SiLU(),nn.Linear(4*hidden,60))
        frequencies=torch.exp(torch.linspace(0,math.log(1000),8))
        self.register_buffer('frequencies',frequencies)

    def epsilon(self,x,condition,t):
        phase=t[:,None]/max(1,self.steps-1)*self.frequencies[None]
        temporal=torch.cat((torch.sin(phase),torch.cos(phase)),-1)
        return self.denoiser(torch.cat((x,condition,temporal),-1))

    def forward(self,batch):
        encoded=self.encoder(batch);c=self.context_projection(encoded['decoder_context'])
        b=len(c);condition=c[:,None].expand(-1,self.modes,-1).reshape(b*self.modes,-1)
        x=fixed_noise(batch,(self.modes,60),salt=75502).reshape(b*self.modes,60)
        for step in range(self.steps-1,-1,-1):
            t=torch.full((len(x),),step,device=x.device,dtype=torch.long)
            ab=self.alpha_bar[step]
            eps=self.epsilon(x,condition,t)
            x0=(x-torch.sqrt(1-ab)*eps)/torch.sqrt(ab)
            # Fixed numeric guard is part of the declared sampler, never fitted
            # from external labels. Residual magnitude can reach80m/coordinate.
            x0=x0.clamp(-8,8)
            if step:
                previous=self.alpha_bar[step-1]
                x=torch.sqrt(previous)*x0+torch.sqrt(1-previous)*eps
            else:x=x0
        residual=x.reshape(b,self.modes,30,2)
        return self.pack(encoded,encoded['baseline_trajectory'][:,None]+self.forecast_scale_m*residual)

    def training_objective(self,batch):
        encoded=self.encoder(batch);condition=self.context_projection(encoded['decoder_context'])
        x0=((batch['future']-encoded['baseline_trajectory'])/self.forecast_scale_m).flatten(1)
        t=torch.randint(self.steps,(len(x0),),device=x0.device)
        noise=torch.randn_like(x0);ab=self.alpha_bar[t,None]
        xt=torch.sqrt(ab)*x0+torch.sqrt(1-ab)*noise
        diffusion=(self.epsilon(xt,condition,t)-noise).square().mean()
        gap=gap_loss(encoded,batch)
        return diffusion+gap,{'epsilon_mse':diffusion.detach(),'gap_mse':gap.detach()}
