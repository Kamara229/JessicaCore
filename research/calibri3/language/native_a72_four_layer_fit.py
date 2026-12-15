"""A7.2 preparation. Reuse the A7.1 transaction, with 24 distinct native
FFN-down matrices across L9-L12. Parent acceptance remains the runner's
responsibility; importing this file never starts a training run."""
from .native_a71_joint_fit import fit_joint

def fit_four_layers(*args,**kwargs):
    assert 'first_layer' not in kwargs
    return fit_joint(*args,**kwargs,first_layer=9)
