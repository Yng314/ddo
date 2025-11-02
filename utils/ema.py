# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for LSGM. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import warnings

import torch
from torch.optim import Optimizer


class EMA(Optimizer):
    def __init__(self, opt, ema_decay):
        self.ema_decay = ema_decay
        self.apply_ema = self.ema_decay > 0.
        self.optimizer = opt
        self.defaults = opt.defaults
        self.state = opt.state
        self.param_groups = opt.param_groups
        
        # Add missing attributes for PyTorch 2.x compatibility
        if hasattr(opt, '_optimizer_step_pre_hooks'):
            self._optimizer_step_pre_hooks = opt._optimizer_step_pre_hooks
        else:
            self._optimizer_step_pre_hooks = {}
        
        if hasattr(opt, '_optimizer_step_post_hooks'):
            self._optimizer_step_post_hooks = opt._optimizer_step_post_hooks
        else:
            self._optimizer_step_post_hooks = {}
        
        if hasattr(opt, '_optimizer_state_dict_pre_hooks'):
            self._optimizer_state_dict_pre_hooks = opt._optimizer_state_dict_pre_hooks
        else:
            self._optimizer_state_dict_pre_hooks = {}
        
        if hasattr(opt, '_optimizer_state_dict_post_hooks'):
            self._optimizer_state_dict_post_hooks = opt._optimizer_state_dict_post_hooks
        else:
            self._optimizer_state_dict_post_hooks = {}
        
        if hasattr(opt, '_optimizer_load_state_dict_pre_hooks'):
            self._optimizer_load_state_dict_pre_hooks = opt._optimizer_load_state_dict_pre_hooks
        else:
            self._optimizer_load_state_dict_pre_hooks = {}
        
        if hasattr(opt, '_optimizer_load_state_dict_post_hooks'):
            self._optimizer_load_state_dict_post_hooks = opt._optimizer_load_state_dict_post_hooks
        else:
            self._optimizer_load_state_dict_post_hooks = {}
        
        # Additional attributes that may be needed
        if hasattr(opt, '_zero_grad_profile_name'):
            self._zero_grad_profile_name = opt._zero_grad_profile_name
        
        if hasattr(opt, '_step_supports_amp_scaling'):
            self._step_supports_amp_scaling = opt._step_supports_amp_scaling

    def step(self, *args, **kwargs):
        retval = self.optimizer.step(*args, **kwargs)

        # stop here if we are not applying EMA
        if not self.apply_ema:
            return retval

        for group in self.optimizer.param_groups:
            ema, params = {}, {}
            for i, p in enumerate(group['params']):
                if p.grad is None:
                    continue
                state = self.optimizer.state[p]

                # State initialization
                if 'ema' not in state:
                    state['ema'] = p.data.clone()

                if p.shape not in params:
                    params[p.shape] = {'idx': 0, 'data': []}
                    ema[p.shape] = []

                params[p.shape]['data'].append(p.data)
                ema[p.shape].append(state['ema'])

            for i in params:
                params[i]['data'] = torch.stack(params[i]['data'], dim=0)
                ema[i] = torch.stack(ema[i], dim=0)
                ema[i].mul_(self.ema_decay).add_(params[i]['data'], alpha=1. - self.ema_decay)

            for p in group['params']:
                if p.grad is None:
                    continue
                idx = params[p.shape]['idx']
                self.optimizer.state[p]['ema'] = ema[p.shape][idx, :]
                params[p.shape]['idx'] += 1

        return retval

    def zero_grad(self, set_to_none: bool = True):
        """Forward zero_grad to the underlying optimizer."""
        return self.optimizer.zero_grad(set_to_none=set_to_none)
    
    def load_state_dict(self, state_dict):
        super(EMA, self).load_state_dict(state_dict)
        # load_state_dict loads the data to self.state and self.param_groups. We need to pass this data to
        # the underlying optimizer too.
        self.optimizer.state = self.state
        self.optimizer.param_groups = self.param_groups
        self.optimizer.defaults = self.defaults

    def swap_parameters_with_ema(self, store_params_in_ema=True):
        """ This function swaps parameters with their ema values. It records original parameters in the ema
        parameters, if store_params_in_ema is true."""

        # stop here if we are not applying EMA
        if not self.apply_ema:
            warnings.warn('swap_parameters_with_ema was called when there is no EMA weights.')
            return

        for group in self.optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if not p.requires_grad:
                    continue
                ema = self.optimizer.state[p]['ema']
                if store_params_in_ema:
                    tmp = p.data.detach()
                    p.data = ema.detach()
                    self.optimizer.state[p]['ema'] = tmp
                else:
                    p.data = ema.detach()
