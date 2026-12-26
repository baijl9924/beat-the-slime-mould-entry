# Beat the Slime Mould Entry

Deterministic, city-agnostic railway designer (`entry.py`) for the Beat the Slime Mould challenge.

## Method
1. Builds candidate 2-edge-connected (2EC) peak-connecting backbones (zero peak bridges, `cut_off_share = 0.0`): an exact HiGHS MILP minimum-weight 2EC spanning subgraph via lazy cut callbacks, plus greedy Euclidean t-spanners (t = 2.2 and 2.6) with T-junction bridge augmentation.
2. Planarizes edge crossings into transfer nodes, adds greedy detour-reducing chords until mean peak-pair detour <= 1.298, prunes redundant edges, and applies Fermat-Torricelli Steiner junction insertion plus Weiszfeld contraction on non-peak junctions.
3. Bends long backbone edges slightly toward dense uncovered corridors when marginal population gain per added km is high and detour remains <= 1.298.
4. Grows dead-end feeder spurs (carrying zero peaks, keeping `cut_off_share = 0.0`) using a 0.45 km dense-region disk-waypoint grid and disk-grazing tips stopping short of 1.0 km (0.96 km safety margin), followed by Fermat leaf merging, binary-search tip shrinking, redundant leaf pruning, and disk-constrained soap-film contraction down to `people_near >= 0.765` (0.97 km radius margin).

## Practice Score (`score.py`)
Overall: 67.3 (5 of 5 cities passed; slime mould baseline is 129.5).

- Berlin: 44.7 (411.8 km vs 922.2 km real; people_near 0.7664 vs 0.6420; detour 1.2900 vs 1.4985; cut_off 0.0000 vs 0.0352)
- Madrid: 60.4 (429.0 km vs 710.4 km real; people_near 0.7664 vs 0.7340; detour 1.2869 vs 1.4535; cut_off 0.0000 vs 0.1281)
- Seoul: 53.2 (585.5 km vs 1100.8 km real; people_near 0.7658 vs 0.7245; detour 1.3012 vs 1.4220; cut_off 0.0000 vs 0.0479)
- Vienna: 69.5 (423.1 km vs 608.6 km real; people_near 0.7683 vs 0.6799; detour 1.2948 vs 1.5957; cut_off 0.0000 vs 0.2713)
- Warsaw: 108.9 (458.6 km vs 421.1 km real; people_near 0.7676 vs 0.5092; detour 1.2884 vs 1.5856; cut_off 0.0000 vs 0.3853)

## Usage
`python entry.py city.json network.json`

Uses only `numpy`, `scipy`, and `networkx`.
