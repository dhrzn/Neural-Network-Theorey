# Neural-Network-Theory

My learning repo for the neural network basics behind my robot-arm
research. The logic in each file is mine (displayed by multiple notes I made to myself)

## Files

- `line_env.py`: the "game," a tiny 1D environment (reset, step, reward, done).
- `neuron.py`: the "player," a single neuron trained by hand-written
  gradient descent.
- `xor.py`: a hidden-layer network in plain Python (2 hidden
  neurons + 1 output) with backpropagation for all 9 dials written by hand.
- `joint_net.py`: a NumPy network (2 inputs, 32 ReLU hidden neurons,
  2 linear outputs) that predicts the two joint angles of a 2D two-link arm
  from a target (x, y).

## Part 1: XOR (`xor.py`)

A single neuron makes one straight comparison, so it can't solve XOR. Two
hidden neurons plus an output neuron can. The file runs a forward pass on the
four XOR rows, computes the loss, writes out the chain-rule slope for each of
the 9 dials, averages the slopes over the four rows (the slope of the MSE),
and applies one update step.

## Part 2: Inverse kinematics network (`joint_net.py`)

**What it does:** takes a tip position (x, y) and predicts the joint angles
(theta1, theta2). Forward kinematics is the easy direction (angles to tip), so
I use it to make the data: pick random angles, compute where the tip lands,
and keep both. The network learns the hard direction, (x, y) to angles.

**What I built:**
- Training set (2000 points) and a separate test set (500 points, different
  seed), so I can check on points the network never trained on.
- Two baselines to judge the network against: a fixed guess (mean of the
  training angles) and the best straight-line model (least squares).
- A forward pass, and a backward pass with matrices (every slope has the same
  shape as its dial).
- Full-batch gradient descent.

**What I learned:**
- Why the angle ranges matter: theta2 is limited to one elbow direction so
  each target has one correct answer.
- Why test data must be unseen, and why baselines are needed to read a score.
- Tip error in meters is the number that matters for an arm, not angle MSE.
- Step size mattered a lot: the same network went from 0.143 m to about
  0.03 m just by raising it.
- In principle (not tested here): too many hidden neurons can memorize, which
  shows up as low training error but higher test error.

## Results (test set, 500 unseen points)

| Model | Test MSE | Mean tip error |
|---|---|---|
| Mean-angle baseline | 0.362 | 0.829 m |
| Straight-line baseline (least squares) | 0.079 | 0.243 m |
| Untrained network (random weights) | 2.647 | 2.771 m |
| Network, step 0.01, 2000 laps | 0.0242 | 0.143 m |
| Network, step 0.1, 5000 laps, weight seed 33 | 0.0016 | 0.03 m |


## Limits

- This is a 2D toy arm, not the xArm.
- Real inverse kinematics usually uses analytic or numerical solvers. A
  learned version is practice.
- I used 32 hidden neurons without testing other sizes. A hidden-size sweep
  is planned for the PyTorch phase.

## Attribution

- I wrote the data generation, baselines, forward pass, backward pass, and
  update rules.
- The training loop assembly in `joint_net.py` was done with Copilot.



## Purpose: why I did this

My research goal is a pair of arms that learn to reach and cooperate in
simulation, trained with reinforcement learning. RL policies are neural
networks, so before using libraries like PyTorch and Stable Baselines3 I
wanted to build one by hand and understand every piece.

Inverse kinematics was a good test problem because I can check the answer.
Forward kinematics gives me the correct angles for any tip position, so I can
make my own training data and grade the network in meters.


**What I learned:**
- A neural network is a chain of simple steps: weighted sum, ReLU, weighted
  sum. Backpropagation is the chain rule applied to that chain.
- A score means nothing alone. Baselines (a fixed guess and a straight line)
  show what the network has to beat, and what the hidden layer adds.
- Train and test data must be separate, so the test is a fair exam.
- A nudge check is how you know your slopes are exactly right, not just
  roughly right.
- Hyperparameters like step size change results a lot, so I plan to test
  them on purpose.


## Part 3: line_env_gym.py

I remade my LineEnv using Gymnasium. Gymnasium gives the standard
structure, and I defined what the agent can see, which actions it can
take, and the movement, reward, and ending rules. This matters for my
project because I'll use the same structure to build an environment
around MuJoCo, so an agent can learn in it.

Right now nothing is learning: it plays one game with random pushes.
It passed Gymnasium's `check_env`.

Run it with:

    python line_env_gym.py

To try a different game, change the seed in `env.reset(seed=43)`.
The same seed gives the same game.



**How this connects to what's next:** the RL policy I will train later is the
same kind of network, and PPO's main job is keeping its updates small and
safe. PyTorch will compute the slopes I wrote by hand here, and I can check
it against my own work.

