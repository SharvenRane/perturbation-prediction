# perturbation-prediction

Predict how a cell's gene expression changes when you perturb it.

The setup is the one used in single cell perturbation modelling. You start
from a baseline expression profile for a cell. You apply a perturbation,
something like a gene knockout or a small molecule, and the cell moves to a
new perturbed state. Each perturbation is represented by a fixed embedding
vector. The model learns a function that takes the baseline profile and the
perturbation embedding and predicts the perturbed profile.

This repo builds that whole loop on synthetic data where the ground truth
response is known, so the behaviour of the model can be checked precisely.

## Why synthetic data

Real perturbation atlases are large and need downloads and preprocessing.
For a portfolio repo that has to run on a laptop CPU in seconds, that gets in
the way. Instead the data is generated from a known response function, so we
can ask sharp questions: does the model recover the true response, and does
it beat the obvious do nothing baseline. Because the generator is fixed by a
seed, every result is reproducible.

The generator supports two regimes:

* A linear response, where the expression shift depends only on the
  perturbation embedding through a fixed linear operator.
* A nonlinear response, where the shift also depends on the cell's own
  baseline state through a tanh interaction gated by the perturbation. This
  is the harder case, because the same perturbation acts differently on
  different cells.

See `src/data.py` for the exact equations.

## The model

`src/model.py` holds a small residual MLP. It concatenates the baseline and
the perturbation embedding, runs them through two hidden layers, and outputs
a shift over genes. The forward pass returns `baseline + shift`.

Predicting the shift rather than the absolute perturbed state is the right
inductive bias here. The trivial predictor for this problem is "the
perturbation does nothing", which is exactly a zero shift. The final layer is
initialised near zero, so an untrained model already sits at that no change
baseline and training only has to learn the deviation from it.

## The no change baseline

The benchmark every perturbation model has to clear is the no change
baseline: assume the perturbation does nothing and predict the baseline
expression unchanged. If a model cannot beat that, it has learned nothing
about the perturbation. `src/metrics.py` computes this baseline error
alongside the model error and the correlation between predicted and true
response shifts.

## Held out perturbations

The meaningful generalization test is not holding out random cells, it is
holding out whole perturbations. `split_dataset` with
`group_by_perturbation=True` makes sure a perturbation seen at test time
never appeared in training, so the model has to generalize across the
perturbation embedding space rather than memorise per perturbation effects.

## Results from an actual run

Running training for 80 epochs on 40 perturbations with 30 cells each, 24
genes, an 8 dimensional perturbation embedding, and a quarter of the
perturbations held out, the evaluation on the held out perturbations gave:

| response  | model MSE | no change MSE | shift correlation |
|-----------|-----------|---------------|-------------------|
| linear    | 0.0836    | 0.9919        | 0.9613            |
| nonlinear | 0.1548    | 1.0024        | 0.9197            |

The model error is well below the no change baseline in both cases, and the
predicted response shift correlates strongly with the ground truth. These are
the numbers this code produced on the seeds in the tests. Your numbers will
match if you run the same configuration.

## Layout

```
src/
  data.py     synthetic perturbation generator and grouped splitter
  model.py    residual MLP that predicts the perturbed expression
  metrics.py  MSE, no change baseline, response correlation
  train.py    training loop and evaluation
tests/
  test_data.py   shapes, determinism, grouped holdout
  test_model.py  forward shapes, near zero init, gradient flow
  test_train.py  beats baseline and correlates with truth, linear and nonlinear
```

## Running it

Install the dependencies in `requirements.txt`, then run the tests:

```
python -m pytest tests/ -q
```

The tests train small models from scratch on CPU and assert the behavioural
claims: the model beats the no change baseline on held out perturbations, and
its predicted response correlates with the ground truth, for both the linear
and nonlinear response functions.

A minimal end to end example:

```python
from src.data import make_synthetic_dataset, split_dataset
from src.model import PerturbationModel
from src.train import train_model, evaluate

ds = make_synthetic_dataset(nonlinear=True, seed=0)
train, test = split_dataset(ds, group_by_perturbation=True, seed=0)

model = PerturbationModel(n_genes=ds.n_genes, embed_dim=ds.embed_dim)
model = train_model(model, train, epochs=80, lr=1e-2, seed=0)

result = evaluate(model, test)
print(result.mse, result.baseline_mse, result.correlation)
print("beats baseline:", result.beats_baseline)
```
