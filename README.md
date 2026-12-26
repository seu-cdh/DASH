# DASH

DASH generates safety-critical driving scenarios based on closed-loop feedback from the ego policy. The generator ranks DenseTNT candidate trajectories by risk, locally refines the top four trajectories, and then re-scores them. Risk-conditioned TD3 adjusts driving actions according to interaction risk and lane deviation.

## Installation

Linux and Python 3.10 are recommended. Compiling the extension requires a C compiler and Python development headers. Run the following commands from the project root

```bash
python -m pip install -r requirements.txt
python setup.py build_ext --inplace
```

## Data and Weights

The scenarios come from the [Waymo Open Motion Dataset](https://waymo.com/open/data/motion/). Obtain the data yourself in accordance with the [data usage terms](https://waymo.com/open/terms/) and convert it to MetaDrive scenarios.

| Directory | Purpose |
| --- | --- |
| `data/ranking/` | Generator training, containing scenarios and closed-loop labels in `labels.pt` |
| `data/generation/` | Scenario generation evaluation and training of vanilla TD3 and risk-conditioned TD3 |
| `data/policy/` | Closed-loop evaluation of both policies |
| `weights/` | Initial DenseTNT weights and trained models |

Files in each scenario directory are numbered consecutively from `0.pkl`, with the datasets split by scenario ID. Each scenario contains a map, trajectories, and an ego vehicle ID. The interacting vehicle is specified by `metadata.objects_of_interest`. Trajectories contain 11 observation frames and 80 future states.

## Training

The generator loads the motion prediction backbone from `weights/densetnt.bin`, learns ranking first, and then freezes the ranker to train the trajectory refinement module. The following commands train the generator, vanilla TD3, and risk-conditioned TD3 in sequence.

```bash
python -m advgen.train --output weights/trained/generator.bin
python -m scene_aware.normal_policy.train --val-ratio 0.1 --val-episodes 75 --adv-prob 0 --generator weights/trained/generator.bin --output weights/trained/vanilla_td3.pt
python -m scene_aware.train --val-ratio 0.1 --val-episodes 75 --initial weights/trained/vanilla_td3.pt --generator weights/trained/generator.bin --output weights/trained/policy.pt
```

The `records` in `labels.pt` use scenario ID strings as keys. For each scenario, world-coordinate trajectories `trajectory` (N × 80 × 2), prior scores `score`, collision flags `collision`, collision steps `step`, and minimum distances `distance` are stored in ascending order of the original candidate index `index`. The scenarios for the refinement stage can be specified using `hard_ids`.


The vanilla TD3 command above trains only on naturalistic scenarios and saves the best weights based on a combined validation score from naturalistic and adversarial scenarios. Setting `--adv-prob` to `0.5` gives each training episode a 50% probability of using an adversarial scenario. Training outputs must be assigned a new path.

## Evaluation

By default, evaluation reads `generator.bin`, `policy.pt`, and `vanilla_td3.pt` from `weights/`. To evaluate the models trained above, use `--weights weights/trained`.

```bash
python run.py generation
python run.py policy
python run.py policy --vanilla-td3
```

By default, evaluation processes all scenarios in the specified directory and prints the aggregate metrics to the terminal. Policy evaluation reports success rate, collision rate, off-road rate, and route completion rate separately under three conditions (naturalistic, fully adversarial, and mixed). Risk gating uses short-horizon replay or generated trajectories provided by the simulator.

Use `--limit 10` to run a trial on the first ten scenarios. Add `--nominal-only` to policy evaluation to run naturalistic scenarios only.

## License

See [LICENSE](LICENSE) for the code license. [Diamond Square](metadrive/libs/diamond_square/LICENSE.txt) and the [Renderpeople pedestrian model](metadrive/assets/models/pedestrian/license.txt) retain their respective licenses and attributions.
