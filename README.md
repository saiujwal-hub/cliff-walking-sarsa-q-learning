# Cliff Walking Using SARSA and Q-Learning

Two Jupyter notebooks implementing tabular reinforcement learning on Gymnasium's
`CliffWalking-v1` environment:

- [`sarsa.ipynb`](sarsa.ipynb): on-policy SARSA.
- [`qlearn.ipynb`](qlearn.ipynb): off-policy Q-learning.

Both agents use an epsilon-greedy behavior policy and a NumPy Q-table. The project
uses tabular methods and does not require PyTorch, CUDA, or a GPU.

## Environment

The agent moves through a 4-by-12 grid from the start in the bottom-left corner
to the goal in the bottom-right corner, avoiding the cliff between them.

| Property | Value |
| --- | --- |
| Environment | `CliffWalking-v1` |
| Observation space | 48 discrete state indices |
| Action space | 4 actions: up, right, down, left |
| Q-table shape | `(48, 4)` |
| Starting state | `36` |
| Normal step reward | `-1` |
| Falling into the cliff | `-100`, then return to the start |
| Episode termination | Reaching the goal |

See the [Gymnasium environment documentation](https://gymnasium.farama.org/environments/toy_text/cliff_walking/).

## Training configuration

Both notebooks use the following settings:

| Parameter | Value |
| --- | --- |
| Configured training episodes | `500` |
| Learning rate, alpha | `0.5` |
| Discount factor, gamma | `0.99` |
| Exploration probability, epsilon | `0.1` |
| Initial Q-values | All zeros |
| Training visualization | Episodes 1, 51, 101, and so on |
| Final testing policy | Greedy action selection with `argmax(Q[state])` |

Each training episode logs its total reward and number of steps. Both notebooks
include a final cell that runs the learned greedy policy in a game window.
Epsilon remains fixed during training; there is no epsilon-decay schedule.

## Algorithm difference

SARSA updates the current action value using the next action selected by the
epsilon-greedy policy:

```text
Q(s, a) <- Q(s, a) + alpha * [reward + gamma * Q(next_state, next_action) - Q(s, a)]
```

Q-learning updates it using the highest estimated next-state action value:

```text
Q(s, a) <- Q(s, a) + alpha * [reward + gamma * max_a Q(next_state, a) - Q(s, a)]
```

SARSA therefore learns from the action actually chosen by its behavior policy,
while Q-learning uses a greedy learning target even when behavior explores.

## Recorded runs

The original notebook outputs showed these results before outputs were cleared
for publication:

| Notebook | Saved run information |
| --- | --- |
| Q-learning | Completed 500 training episodes; one final greedy test returned reward `-13` in `13` steps |
| SARSA | Completed 200 training episodes before an interruption during the episode-201 rendering; no final greedy-test result was recorded |

These are individual recorded runs, not a statistical comparison. The notebooks
do not set random seeds, so a fresh execution can produce different results.
Both remain configured for 500 training episodes.

## Run on Windows

Open a PowerShell terminal in the cloned repository and create a Python environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Open either notebook in JupyterLab and run its cells from top to bottom. In VS Code,
install the Python and Jupyter extensions, open a notebook, and select the
`.venv\Scripts\python.exe` interpreter as its kernel.

The first two SARSA cells install Gymnasium. They can be skipped if the requirements
have already been installed in the selected kernel.

Training periodically opens a Pygame window, so run the notebooks in a local
desktop session. To train without those windows, set `render = False` in the
training loop. The final testing cell still opens its own game window.

## Notebook state

Published notebooks retain their original algorithm code. Old cell outputs and
execution counts were cleared, and kernel metadata was made portable. The Q-table
is held in memory, so run the training cells before the final testing cell.
