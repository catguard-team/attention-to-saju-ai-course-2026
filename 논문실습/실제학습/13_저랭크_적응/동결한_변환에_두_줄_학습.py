"""Original NumPy LoRA experiment, reporting training, held-out and merge results."""
import argparse
import json
from pathlib import Path
import numpy as np

def run(seed=31,steps=1600):
    rng=np.random.default_rng(seed)
    din,dout,rank,alpha=6,8,2,4
    scale=alpha/rank
    base=rng.normal(scale=.3,size=(dout,din))
    fixed=base.copy();base.setflags(write=False)
    teacher_u=rng.normal(scale=.35,size=(dout,2))
    teacher_v=rng.normal(scale=.35,size=(2,din))
    teacher=base+teacher_u@teacher_v
    train=rng.normal(size=(64,din))
    test=rng.normal(size=(24,din))
    train_y=train@teacher.T
    test_y=test@teacher.T
    a=rng.normal(scale=.1,size=(rank,din));b=np.zeros((dout,rank))
    initial_a=a.copy()
    def predict(x):
        return x@base.T+scale*((x@a.T)@b.T)
    def mse(x,y):
        return float(np.square(predict(x)-y).mean())
    scores=[]
    for step in range(steps+1):
        z=train@a.T
        error=predict(train)-train_y
        if step in {0,10,100,400,steps}:
            scores.append({'step':step,'training_mse':float(np.mean(error**2))})
        if step==steps:break
        # Derivative of the mean over all 64×8 scalar training outputs.
        dy=2*error/error.size
        db=scale*dy.T@z
        da=scale*(dy@b).T@train
        if step==0:
            assert not da.any() and np.any(db)
        a-=.2*da;b-=.2*db
        if step==0:assert np.array_equal(a,initial_a)
    adapter=scale*b@a
    merged=base+adapter
    held_out=mse(test,test_y)
    difference=float(np.max(np.abs(predict(test)-test@merged.T)))
    assert np.array_equal(base,fixed) and np.linalg.matrix_rank(adapter)<=rank
    assert held_out<1e-8 and difference<1e-12
    return {'seed':seed,'shapes':{'W0':[dout,din],'A':[rank,din],'B':[dout,rank]},
            'rank_limit':rank,'alpha':alpha,'scaling':scale,'base_weights_frozen':base.size,
            'trained_scalars':a.size+b.size,'full_weight_update_scalars':base.size,
            'training_inputs':len(train),'held_out_inputs':len(test),'scores':scores,
            'held_out_mse':held_out,'merged_output_max_difference':difference,
            'numerical_rank':int(np.linalg.matrix_rank(adapter)),'first_step_dA_zero':True,
            'numpy':np.__version__}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);args=p.parse_args()
    txt=json.dumps(run(),ensure_ascii=False,indent=2)
    if args.out:args.out.write_text(txt+'\n')
    print(txt)
