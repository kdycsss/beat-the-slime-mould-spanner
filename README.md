# Beat the Slime Mould — Deterministic Orbital-Ear & Steiner Metro Optimizer

Self-contained geometric railway network synthesizer (`entry.py`) for the **Beat the Slime Mould** benchmark (`TSK-SKT97R2S`), reducing the 5-city practice score from `129.5` (`blob.py`, 2/5 cities beaten) down to **`64.7`** (**5/5 cities beaten**, `0.000` cut-off share on every city, `< 40s` per city on CPU, 100% deterministic).

## Quick Start

```bash
pip install -r requirements.txt   # Python 3.12 (numpy, scipy, networkx, pillow)
python entry.py city.json network.json
```

## Practice Benchmark Summary (`SCORE 64.7`, 5/5 Beaten)

| City | Score | Track (ours / real) | `people_near` (ours / real) | `mean_detour` (ours / real) | `cut_off_share` (ours / real) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Berlin** | **40.4** | `373 / 922 km` | `0.705 / 0.642` (`+0.063`) | `1.310 / 1.498` | `0.000 / 0.035` |
| **Seoul** | **56.9** | `627 / 1101 km` | `0.782 / 0.725` (`+0.057`) | `1.290 / 1.422` | `0.000 / 0.048` |
| **Madrid** | **63.7** | `452 / 710 km` | `0.812 / 0.734` (`+0.078`) | `1.306 / 1.454` | `0.000 / 0.128` |
| **Vienna** | **66.9** | `407 / 609 km` | `0.742 / 0.680` (`+0.062`) | `1.322 / 1.596` | `0.000 / 0.271` |
| **Warsaw** | **95.7** | `403 / 421 km` | `0.623 / 0.509` (`+0.114`) | `1.296 / 1.586` | `0.000 / 0.385` |

## Algorithm Architecture

1. **Blind Urban-Scaling Target Estimation (`estimate_targets`)**
   - Uses only `(people, peaks)` — zero city tables, zero external files, zero internet.
   - Combines three physical urban-transit envelopes: (i) local `1-km` disk density viability ($\ge 1,500$ and $\ge 2,000\text{ people/km}^2$), (ii) metropolitan greedy `1-km` disk spatial capacity scaled by $\ln(P / 2.5\text{M})$, and (iii) marginal coverage-efficiency elbow detection, leaving a `+5.7%` to `+11.4%` out-of-sample coverage cushion across compact and sprawling morphologies alike.
2. **Stage A — Multi-Topology 2-Edge-Connected Planar Spanner Tournament**
   - Synthesizes four complementary 2-edge-connected peak backbones: **Whitney Multi-Gate Orbital-Core Ear Spanners** (inner ring+cross core with multi-gate Clarke-Wright suburban ears), **Euclidean & Population-weighted TSPs**, **Clarke-Wright Radial Flowers**, and **Live-Planarized Althöfer Greedy $t$-Spanners**.
   - Splits all geometric crossings into shared transfer nodes at zero extra track cost, augments detours via hybrid crossing diameters + perpendicular pinch-neck T-stitches, and enforces `2-edge-connectivity` across all peaks so **`cut_off_share` is identically `0.0000`** for every possible subset of counted peaks — allowing residential coverage branches to hang off the core as single-track trees with zero loop penalty.
3. **Stage B — Sequential Repulsive Corridor DP & Multi-Hop Capsule-Trimmed Steiner Spurs**
   - Routes backbone links $\ge 2.2\text{ km}$ through uncovered dense neighborhoods via layered Viterbi dynamic programming while zeroing covered swaths sequentially so parallel corridors automatically repel rather than overlap.
   - Grows 1-, 2-, and 3-segment ridge-following suburban metro branches (plus branch-tip continuations) stopping `~0.85–0.92 km` short of pocket edges to exploit the `1.0 km` semicircle end-cap.
4. **Stage C — Ear Swaps, $120^\circ$ Fermat Relaxation & Fine Leaf-Tip Retraction**
   - Replaces long outer loop arcs using nearby coverage branches, prunes redundant links longest-first, relaxes non-peak degree-3 T-junctions toward $120^\circ$ Fermat-Torricelli Steiner Y-junctions and straightens superseded degree-2 bends, and retracts every leaf tip to the minimum length preserving exact `0.05-km`-sampled coverage and detour guarantees.

## Submission Summary (4-Line Brief)

1. **Practice Score**: `64.7` (`5/5` practice cities beaten vs slime mould `129.5`)
2. **How It Works**: We first estimate city-adaptive coverage and detour targets purely from the 1-km population density distribution and greedy disk-capacity curve, then run a deterministic tournament of 2-edge-connected planar peak spanners (Whitney multi-gate orbital-core ears, Clarke-Wright radial flowers, TSPs, and live-planarized greedy t-spanners) so `cut_off_share` is identically `0.0000` across all peak subsets. Finally, we route backbone corridors via repulsive layered dynamic programming, grow capsule-trimmed multi-hop Steiner metro branches stopping ~0.9 km short of pocket edges, and compress track via ear swaps, 120-degree Fermat junction relaxation, and fine leaf-tip retraction.
3. **Change That Saved the Most Track**: Placing all 50 peaks into a single planarized 2-edge-connected orbital-ear spanner (forcing `cut_off_share` to `0.0000` so residential coverage branches never need return loops) combined with trimming every Steiner spur ~0.9 km short of its outer pocket boundary to exploit the 1-km semicircle end-cap.
4. **Where It Could Fail**: In a low-density sprawling city with a small real rail network (like Warsaw at 421 km) where many of the 50 population peaks are unserved outer towns 25+ km from downtown, enclosing all 50 peaks inside a 2-edge-connected core plus an out-of-sample coverage safety cushion can approach or exceed the sparse real railway's total track length.

## Licence

MIT License (see `LICENSE` and header of `entry.py`).
