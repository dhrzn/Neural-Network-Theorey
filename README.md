# RL-Theorey

My learning repo for the neural network and RL basics behind my robot-arm
research. Everything here is written from scratch.

## Files

- `line_env.py` is the "game": a tiny 1D environment where we define the
  world and the rules (reset, step, reward, done).
- `neuron.py` is the "player": a single neuron trained by hand-written
  gradient descent to learn how to play the game.
- `xor_backward.py` is a hidden-layer network in plain Python (2 hidden
  neurons) with backpropagation written by hand, trained on XOR.
- `xor_numpy.py` is the same idea in NumPy, with a wider hidden layer.

## Why XOR?

A single neuron can only make one comparison (one straight dividing line),
so it can never solve XOR. XOR is the smallest problem where that fails,
which makes it a good test for hidden layers.

## What I learned

1. **A hidden layer lets the network combine several comparisons.** Each
   hidden neuron makes its own comparison, and the output neuron combines
   them. I first hand-built a working set of weights to prove a solution
   exists.

2. **Backpropagation through two layers is the chain rule.** I wrote the
   slopes for all 9 weights and biases by hand. I checked them by nudging a
   weight by 0.000001 and comparing the measured slope to my formula. They
   matched.

3. **Training can get stuck.** Starting from small random weights, the
   2-neuron version got stuck on all 5 seeds I tried (error stalled at 0.5,
   0.25, or 0.125). The cause is ReLU: if a neuron's weighted sum is negative
   on every input, its slope is 0, so its weights never change.

4. **A wider hidden layer gives the network backup.** With 8 hidden neurons
   (and no ReLU on the output), `xor_numpy.py` solved XOR on every seed I
   tried, and the error went to nearly zero. More neurons improve the odds
   but do not guarantee a solve.

## Results

| Version | Hidden neurons | Seeds tried | Solved XOR |
|---|---|---|---|
| `xor_backward.py` | 2 | 5 | 0 |
| `xor_numpy.py` | 8 | 10 | 10 |

## Running the code

    python xor_backward.py
    python xor_numpy.py

Change `random.seed(...)` or `seed = ...` to try different starting weights.

## Next

- A NumPy network that predicts joint angles from a target position
  (inverse kinematics for a two-link arm)
- Turn `line_env.py` into a Gymnasium environment
- PyTorch, then connect it to the MuJoCo arm environment
