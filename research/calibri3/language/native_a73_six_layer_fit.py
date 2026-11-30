"""Prepared A7.3: joint gradient over 36 FFN-down matrices L7-L12.
No training runs on import; accepted parent must be resolved by a runner."""
from .native_a71_joint_fit import fit_joint

def fit_six_layers(*args,**kwargs):
    assert 'first_layer' not in kwargs
    return fit_joint(*args,**kwargs,first_layer=7)
