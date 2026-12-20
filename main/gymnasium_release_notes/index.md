# Gymnasium Release Notes

## v1.4.0

*Released on 2026-10-05 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.4.0) - [PyPI](https://pypi.org/project/gymnasium/1.4.0/)*

### Gymnasium v1.4.0

This release adds `max_concurrency` to `AsyncVectorEnv`, support for arbitrary node and edge spaces in `Graph`, optional key sorting for `Dict`, generic typing for vector environments, and a large number of bug fixes across spaces, wrappers, vector environments and MuJoCo rendering.

#### New Features

* Added `max_concurrency` to `AsyncVectorEnv` to cap how many sub-environments run `reset`/`step` at once, reducing CPU oversubscription when the number of environments exceeds the number of cores. Also usable via `gym.make_vec(..., vectorization_mode="async", vector_kwargs={"max_concurrency": N})` by @lawliet206 ([https://github.com/Farama-Foundation/Gymnasium/pull/1673](https://github.com/Farama-Foundation/Gymnasium/pull/1673))
* `Graph` spaces now accept `Dict` and `Tuple` spaces for their node and edge spaces, enabling heterogeneous graphs and named node/edge features by @2ToTheNthPower ([https://github.com/Farama-Foundation/Gymnasium/pull/1514](https://github.com/Farama-Foundation/Gymnasium/pull/1514))
* Added a keyword-only `sort_keys` argument to `Dict` spaces. It defaults to `True` (existing behaviour), while `sort_keys=False` preserves the insertion order of the keys, including through wrappers such as `FrameStackObservation` by @quinnarnold ([https://github.com/Farama-Foundation/Gymnasium/pull/1675](https://github.com/Farama-Foundation/Gymnasium/pull/1675))
* `VectorEnv`, its subclasses and the vector wrappers are now generic types by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1752](https://github.com/Farama-Foundation/Gymnasium/pull/1752))
* The environment checkers (`check_env` and the passive checker run by `make`) now verify that `reset` and `step` return distinct observation and info objects each timestep, preventing buffers being silently overwritten in replay/rollout buffers. This found and fixed two `info` elements in `Humanoid` and `HumanoidStandup` that reused the same buffer between timesteps by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1683](https://github.com/Farama-Foundation/Gymnasium/pull/1683))

#### Bug Fixes

It seems that the agents have reached Gymnasium, so a large quantity of previously unknown bugs have been reported and resolved.

##### Spaces

* Fixed `Discrete.contains` and `Box.contains` raising `OverflowError` for integers outside the space’s dtype range, they now return `False` by @nikolauspschuetz ([https://github.com/Farama-Foundation/Gymnasium/pull/1648](https://github.com/Farama-Foundation/Gymnasium/pull/1648), [https://github.com/Farama-Foundation/Gymnasium/pull/1663](https://github.com/Farama-Foundation/Gymnasium/pull/1663))
* Fixed integer overflow in `MultiDiscrete.contains` for negative `start` values and small dtypes by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1622](https://github.com/Farama-Foundation/Gymnasium/pull/1622))
* Fixed `Box.sample` never returning values near the limits of signed integer dtypes by @shoutoutuoadi325 ([https://github.com/Farama-Foundation/Gymnasium/pull/1666](https://github.com/Farama-Foundation/Gymnasium/pull/1666))
* Fixed `Text` space charset ordering being non-deterministic under Python hash randomization, making seeded samples reproducible across processes by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1626](https://github.com/Farama-Foundation/Gymnasium/pull/1626))
* `Text` spaces now reject charset elements that are more than one character long by @adarshsm ([https://github.com/Farama-Foundation/Gymnasium/pull/1653](https://github.com/Farama-Foundation/Gymnasium/pull/1653))
* Fixed `flatten` and `flatten_space` disagreeing on the dtype of `OneOf` spaces, so `FlattenObservation` observations are contained in its observation space, and `OneOf` spaces containing `Text` can be flattened by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1674](https://github.com/Farama-Foundation/Gymnasium/pull/1674))
* `is_space_dtype_shape_equiv` now requires `Tuple` spaces to have equal lengths, previously a shorter `Tuple` could be accepted (or an `IndexError` raised) by @Doribelove ([https://github.com/Farama-Foundation/Gymnasium/pull/1694](https://github.com/Farama-Foundation/Gymnasium/pull/1694))

#### Wrappers

* Fixed several wrappers not recording all of their constructor arguments, meaning environments rebuilt with `gym.make(env.spec)` either raised a `TypeError` or silently used default arguments:
  * `AddRenderObservation` recorded stale argument names from `PixelObservationWrapper` by @uttam12331 ([https://github.com/Farama-Foundation/Gymnasium/pull/1658](https://github.com/Farama-Foundation/Gymnasium/pull/1658))
  * `DiscretizeAction`, `DiscretizeObservation`, `RecordEpisodeStatistics`, `RecordVideo` and `StickyAction` by @mkzung ([https://github.com/Farama-Foundation/Gymnasium/pull/1664](https://github.com/Farama-Foundation/Gymnasium/pull/1664))
  * `ArrayConversion` and its `JaxToNumpy`, `JaxToTorch` and `NumpyToTorch` subclasses by @mkzung ([https://github.com/Farama-Foundation/Gymnasium/pull/1667](https://github.com/Farama-Foundation/Gymnasium/pull/1667))
* `DiscretizeObservation` and `DiscretizeAction` now support n-dimensional `Box` spaces by flattening them by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1691](https://github.com/Farama-Foundation/Gymnasium/pull/1691), [https://github.com/Farama-Foundation/Gymnasium/pull/1703](https://github.com/Farama-Foundation/Gymnasium/pull/1703))
* `DtypeObservation` now keeps a `Discrete` observation space when changing dtype and accepts NumPy dtype descriptors (e.g. `np.float32`, `"float32"`) by @teddytennant and @NaCr05 ([https://github.com/Farama-Foundation/Gymnasium/pull/1688](https://github.com/Farama-Foundation/Gymnasium/pull/1688), [https://github.com/Farama-Foundation/Gymnasium/pull/1706](https://github.com/Farama-Foundation/Gymnasium/pull/1706))
* `ResizeObservation` now preserves singleton channel dimensions (e.g. `(H, W, 1)` observations) by @NaCr05 ([https://github.com/Farama-Foundation/Gymnasium/pull/1704](https://github.com/Farama-Foundation/Gymnasium/pull/1704))
* `RescaleAction` now raises an `InvalidBound` error when a min action equals the max action, rather than producing `nan` actions by @mkzung ([https://github.com/Farama-Foundation/Gymnasium/pull/1665](https://github.com/Farama-Foundation/Gymnasium/pull/1665))
* `NormalizeObservation` and `NormalizeReward` (including the vector versions) now reject invalid `gamma` and `epsilon` values, which previously produced `nan` or diverging outputs by @DenisDrobyshev ([https://github.com/Farama-Foundation/Gymnasium/pull/1669](https://github.com/Farama-Foundation/Gymnasium/pull/1669))
* `RecordVideo` now reports a single clear error when the environment’s render mode is incompatible, instead of three by @DenisDrobyshev ([https://github.com/Farama-Foundation/Gymnasium/pull/1671](https://github.com/Farama-Foundation/Gymnasium/pull/1671))

#### VectorEnv

* Fixed vector `RecordEpisodeStatistics` reporting incorrect episode statistics with `SAME_STEP` autoreset by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1624](https://github.com/Farama-Foundation/Gymnasium/pull/1624))
* Fixed vector `NormalizeReward` under `SAME_STEP` autoreset by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1668](https://github.com/Farama-Foundation/Gymnasium/pull/1668))
* Fixed vector environments modifying the sub-environment’s class-level `metadata` when setting `autoreset_mode` by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1623](https://github.com/Farama-Foundation/Gymnasium/pull/1623))
* Fixed `AsyncVectorEnv` shared memory for dtypes without an `array` module typecode, e.g., `float16` by @teddytennant ([https://github.com/Farama-Foundation/Gymnasium/pull/1632](https://github.com/Farama-Foundation/Gymnasium/pull/1632))

#### Env

* MuJoCo environments’ `default_camera_config` now takes effect when no `camera_id` or `camera_name` is given, previously it was ignored as the fixed `"track"` camera was always used. Note that this changes the rendered output of MuJoCo environments by @Functionhx ([https://github.com/Farama-Foundation/Gymnasium/pull/1618](https://github.com/Farama-Foundation/Gymnasium/pull/1618))
* Fixed mouse and scroll camera controls in `human`-rendered MuJoCo environments with MuJoCo 3.11+ by @Yuming-Lee24 ([https://github.com/Farama-Foundation/Gymnasium/pull/1678](https://github.com/Farama-Foundation/Gymnasium/pull/1678))
* `MujocoEnv` no longer shrinks an offscreen framebuffer size declared in the model XML by @midhunxavier ([https://github.com/Farama-Foundation/Gymnasium/pull/1642](https://github.com/Farama-Foundation/Gymnasium/pull/1642))
* Fixed the `CarRacing` HUD score overflowing due to float formatting by @Fstarnb ([https://github.com/Farama-Foundation/Gymnasium/pull/1639](https://github.com/Farama-Foundation/Gymnasium/pull/1639))
* `CliffWalking` now uses the new Farama pixel art for rendering by @MannXo ([https://github.com/Farama-Foundation/Gymnasium/pull/1713](https://github.com/Farama-Foundation/Gymnasium/pull/1713))

#### Utilities

* Fixed `make` and `make_vec` rejecting registered environments whose entry point is a `Wrapper` subclass by @tandede ([https://github.com/Farama-Foundation/Gymnasium/pull/1672](https://github.com/Farama-Foundation/Gymnasium/pull/1672))
* Fixed `check_environments_match` comparing `env_b`’s observation space to itself by @betacatsling ([https://github.com/Farama-Foundation/Gymnasium/pull/1708](https://github.com/Farama-Foundation/Gymnasium/pull/1708))
* Fixed determinism checks in the environment checker by snapshotting observations that are reused between steps, and comparing the current RNG state in `check_step_determinism` by @zjn20030811 and @NaCr05 ([https://github.com/Farama-Foundation/Gymnasium/pull/1682](https://github.com/Farama-Foundation/Gymnasium/pull/1682), [https://github.com/Farama-Foundation/Gymnasium/pull/1705](https://github.com/Farama-Foundation/Gymnasium/pull/1705))
* Fixed several bugs in `play`: window resizing drift and float sizes, a crash on `KEYUP` events and validation of `zoom` by @Ankush0077 ([https://github.com/Farama-Foundation/Gymnasium/pull/1633](https://github.com/Farama-Foundation/Gymnasium/pull/1633))

#### Third-Party Environments

3 new community environments have been added to the [third-party environments list](https://gymnasium.farama.org/environments/third_party_environments/): WireHarness-MultiGripper-RL, Ignis and Kraken Crossing.

**Full Changelog:** [https://github.com/Farama-Foundation/Gymnasium/compare/v1.3.0…v1.4.0](https://github.com/Farama-Foundation/Gymnasium/compare/v1.3.0...v1.4.0)

## v1.3.0

*Released on 2026-04-22 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.3.0) - [PyPI](https://pypi.org/project/gymnasium/1.3.0/)*

### Gymnasium v1.3.0

This release brings a new Taxi environment version, a new `RepeatAction` wrapper, and a range of bug fixes across vector environments and wrappers.

#### Core Changes

* The `Taxi` environment has been updated to `v4` to correct the `is_rainy` implementation, which previously did not behave as documented by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1561](https://github.com/Farama-Foundation/Gymnasium/pull/1561))
* `pygame` has been replaced with [`pygame-ce`](https://pyga.me/), unlocking Python 3.14 compatibility. The drop-in replacement preserves the existing rendering behaviour by @mwydmuch ([https://github.com/Farama-Foundation/Gymnasium/pull/1512](https://github.com/Farama-Foundation/Gymnasium/pull/1512))
* Added `RepeatAction` wrapper that repeats a given action for a fixed number of steps, useful for frame-skipping and coarser control loops by @Lidang-Jiang ([https://github.com/Farama-Foundation/Gymnasium/pull/1553](https://github.com/Farama-Foundation/Gymnasium/pull/1553))
* Optimised `Box.__init__` to reduce overhead through lazy evaluation of variables by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1529](https://github.com/Farama-Foundation/Gymnasium/pull/1529))
* Fix vector `RecordVideo` wrapper to remove memory leaks across episodes by @JonahFSD ([https://github.com/Farama-Foundation/Gymnasium/pull/1527](https://github.com/Farama-Foundation/Gymnasium/pull/1527))
* Fix Vector `NormalizeReward` wrapper to work identically as the non-vectorized version by @JonahFSD ([https://github.com/Farama-Foundation/Gymnasium/pull/1526](https://github.com/Farama-Foundation/Gymnasium/pull/1526))

#### Bug Fixes

* Removed the `VectorEnv` destructor, which was causing `VectorEnv.close()` to be called unintentionally by @TimSchneider42 ([https://github.com/Farama-Foundation/Gymnasium/pull/1522](https://github.com/Farama-Foundation/Gymnasium/pull/1522))
* Fixed `NormalizeObservation` vectorized wrapper to override the `observation_space` and a `float32` cast by @JonahFSD ([https://github.com/Farama-Foundation/Gymnasium/pull/1528](https://github.com/Farama-Foundation/Gymnasium/pull/1528))
* Fixed `RenderFrame`’s typing by @jorenham ([https://github.com/Farama-Foundation/Gymnasium/pull/1560](https://github.com/Farama-Foundation/Gymnasium/pull/1560))
* Fixed A2C tutorial’s entropy computation when a scalar (rather than tensor) is passed to the loss function by @epoint95 ([https://github.com/Farama-Foundation/Gymnasium/pull/1524](https://github.com/Farama-Foundation/Gymnasium/pull/1524))

#### Third-Party Environments

10 new community environments have been added to the [third-party environments list](https://gymnasium.farama.org/environments/third_party_environments/), including a new Cybersecurity environments section.

**Full Changelog:** [https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.3…v1.3.0](https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.3...v1.3.0)

## v1.2.3

*Released on 2025-12-18 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.2.3) - [PyPI](https://pypi.org/project/gymnasium/1.2.3/)*

### Gymnasium V1.2.3

This is a minor release with the most significant being changing the dependency  for “gymnasium[box2d]” from [box2d-py](https://pypi.org/project/box2d-py) to [box2d](https://pypi.org/project/Box2D/). See [https://github.com/Farama-Foundation/Gymnasium/pull/1474](https://github.com/Farama-Foundation/Gymnasium/pull/1474) for more detail.

Additionally, we’re fixed several typos and added a couple of third-party projects. Lastly, we fixed the create an environment tutorial to use NumPy [row, col] in [https://github.com/Farama-Foundation/Gymnasium/pull/1490](https://github.com/Farama-Foundation/Gymnasium/pull/1490)

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.2…v1.2.3](https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.2...v1.2.3)

## V1.2.2

*Released on 2025-11-04 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.2.2) - [PyPI](https://pypi.org/project/gymnasium/1.2.2/)*

### Gymnasium v1.2.2

This is a minor update just to add `Discrete.dtype` and improve `DictInfoToList`

These additional changes were made

* Add `Discrete.dtype` parameter by @VadimBim in [https://github.com/Farama-Foundation/Gymnasium/pull/1467](https://github.com/Farama-Foundation/Gymnasium/pull/1467)
* Improve `MultiDiscrete.dtype` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/1469](https://github.com/Farama-Foundation/Gymnasium/pull/1469)
* Improve `DictInfoToList` to support vector info with missing binary key by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/1466](https://github.com/Farama-Foundation/Gymnasium/pull/1466)

Thanks to Wispr for their support of the project

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.1…v1.2.2](https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.1...v1.2.2)

## v1.2.1

*Released on 2025-09-23 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.2.1) - [PyPI](https://pypi.org/project/gymnasium/1.2.1/)*

### Gymnasium v1.2.1

Minor update that adds new wrappers, optimizes several environment functions and fixes several bugs.

#### New Features

* Added new wrappers to discretize observations and actions (`gymnasium.wrappers.DiscretizeObservation` and `gymnasium.wrappers.DiscretizeAction`) by @sparisi ([https://github.com/Farama-Foundation/Gymnasium/pull/1411](https://github.com/Farama-Foundation/Gymnasium/pull/1411))
* Add vector-based `RecordVideo` wrapper that allows recording all sub-environments at the same time by @sparisi ([https://github.com/Farama-Foundation/Gymnasium/pull/1418](https://github.com/Farama-Foundation/Gymnasium/pull/1418))
* Add new customization to Frozen Lake for reward schedule and success rate by @Tayzn ([https://github.com/Farama-Foundation/Gymnasium/pull/1363](https://github.com/Farama-Foundation/Gymnasium/pull/1363))
* Add tutorial on action masking by @dantp-ai ([https://github.com/Farama-Foundation/Gymnasium/pull/1345](https://github.com/Farama-Foundation/Gymnasium/pull/1345))
* Optimize several environment functions for Blackjack and Mujoco-Humanoid by @aseembits93 ([https://github.com/Farama-Foundation/Gymnasium/pull/1426](https://github.com/Farama-Foundation/Gymnasium/pull/1426), [https://github.com/Farama-Foundation/Gymnasium/pull/1429](https://github.com/Farama-Foundation/Gymnasium/pull/1429), [https://github.com/Farama-Foundation/Gymnasium/pull/1428](https://github.com/Farama-Foundation/Gymnasium/pull/1428) and [https://github.com/Farama-Foundation/Gymnasium/pull/1436](https://github.com/Farama-Foundation/Gymnasium/pull/1436))

#### Fixes

* Fixes memory leak in recording by @pascal-roth in [https://github.com/Farama-Foundation/Gymnasium/pull/1444](https://github.com/Farama-Foundation/Gymnasium/pull/1444)
* Fix “pygame is not responding” when rendering the pygame window in the Taxi environment by @RizkySugiharto ([https://github.com/Farama-Foundation/Gymnasium/pull/1410](https://github.com/Farama-Foundation/Gymnasium/pull/1410))
* Fix the vector wrapper warnings by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1415](https://github.com/Farama-Foundation/Gymnasium/pull/1415))
* Fix `AsyncVectorEnv.step` from hanging forever by @matinmoezzi ([https://github.com/Farama-Foundation/Gymnasium/pull/1419](https://github.com/Farama-Foundation/Gymnasium/pull/1419))
* Clear markers after rendering for MuJoCo OffscreenViewers by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1420](https://github.com/Farama-Foundation/Gymnasium/pull/1420))
* Fix array-conversion for torch cuda tensors by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1439](https://github.com/Farama-Foundation/Gymnasium/pull/1439))
* Add missing dependency on packaging to array-api feature by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1437](https://github.com/Farama-Foundation/Gymnasium/pull/1437))

Thank you to all the contributors

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.0…v1.2.1](https://github.com/Farama-Foundation/Gymnasium/compare/v1.2.0...v1.2.1)

## v1.2.0

*Released on 2025-06-27 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.2.0) - [PyPI](https://pypi.org/project/gymnasium/1.2.0/)*

### Gymnasium v1.2.0

In Gym [v0.24](https://github.com/openai/gym/releases/tag/0.24.0), v4 MuJoCo environments were added that used a different simulator (mujoco, not mujoco-py).
Having been 3 years since v0.24 and with mujoco-py being unmaintained, it is limiting our ability to support Python 3.13.
Therefore, in this release, we have moved the MuJoCo v2 and v3 to the [Gymnasium-Robotics](https://github.com/Farama-Foundation/gymnasium-robotics) project, meaning the users who cannot upgrade to the v4 or v5 MuJoCo environments should update their code to:

```default
import gymnasium as gym
import gymnasium_robotics  # `pip install "gymnasium-robotics[mujoco-py]"`

gym.register_envs(gymnasium_robotics)  # optional

env = gym.make("Humanoid-v3")
```

In addition, we have added support for Python 3.13 (and dropped Python 3.8 and 3.9 following NumPy and other projects).

#### New Features

* Add `AddWhiteNoise` and `ObstructView` wrappers that add noise to RGB renderings either across the whole image or sections by @sparisi ([https://github.com/Farama-Foundation/Gymnasium/pull/1243](https://github.com/Farama-Foundation/Gymnasium/pull/1243))
* Adds rainy and fickle options for Taxi environment that were implemented in the original paper by @foreverska ([https://github.com/Farama-Foundation/Gymnasium/pull/1315](https://github.com/Farama-Foundation/Gymnasium/pull/1315))
* Add `wrappers.ArrayConversion`, a generic conversion wrapper between Array API compatible frameworks (like NumPy, Torch, Jax, etc) by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1333](https://github.com/Farama-Foundation/Gymnasium/pull/1333))
* Add garbage collector on RecordVideo wrapper to prevent out of memory problems by @vicbentu ([https://github.com/Farama-Foundation/Gymnasium/pull/1378](https://github.com/Farama-Foundation/Gymnasium/pull/1378))

#### Bug Fixes

* Fix MuJoCo add_markers for mujoco>=3.2 by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1329](https://github.com/Farama-Foundation/Gymnasium/pull/1329))
* Update CliffWalking version in envs registry by @abouelsaadat ([https://github.com/Farama-Foundation/Gymnasium/pull/1334](https://github.com/Farama-Foundation/Gymnasium/pull/1334))
* Fix jax 0.6.0 regression in jax_to_numpy by @GaetanLepage ([https://github.com/Farama-Foundation/Gymnasium/pull/1361](https://github.com/Farama-Foundation/Gymnasium/pull/1361))
* Fix Atari Preprocessing to only check env has NOOP action when `noop_max>0` by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1393](https://github.com/Farama-Foundation/Gymnasium/pull/1393))
* Fix all warnings in tests/spaces by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1396](https://github.com/Farama-Foundation/Gymnasium/pull/1396))
* Don’t override SDL’s audio driver on Linux by @AnErrupTion ([https://github.com/Farama-Foundation/Gymnasium/pull/1387](https://github.com/Farama-Foundation/Gymnasium/pull/1387))

In addition, this release includes numerous updates to the documentation, most importantly to the introductory pages, with an aim to make them easier for new users of Gymnasium or RL to understand.

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v1.1.1…v1.2.0](https://github.com/Farama-Foundation/Gymnasium/compare/v1.1.1...v1.2.0)

## Gymnasium v1.1.1

*Released on 2025-03-06 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.1.1) - [PyPI](https://pypi.org/project/gymnasium/1.1.1/)*

### Changes

* Remove assert on metadata render modes for MuJoCo-based environments in `mujoco_env.py` ([https://github.com/Farama-Foundation/Gymnasium/pull/1328](https://github.com/Farama-Foundation/Gymnasium/pull/1328))
* Update `wrappers.vector.NumpyToTorch` to refer to `numpy` instead of `jax`  by @pkuderov in [https://github.com/Farama-Foundation/Gymnasium/pull/1319](https://github.com/Farama-Foundation/Gymnasium/pull/1319)

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v1.1.0…v1.1.1](https://github.com/Farama-Foundation/Gymnasium/compare/v1.1.0...v1.1.1)

## v1.1.0

*Released on 2025-02-26 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.1.0) - [PyPI](https://pypi.org/project/gymnasium/1.1.0/)*

### Gymnasium v1.1

In this release, we fix several bugs with Gymnasium v1.0 along with new features to improve the changes made.

With the release of Gymnasium v1.0, one of the major changes we made was to the vector environment implementation, improving how users interface with it and extend it. Some users noted that they required backward compatibility with how vector environments automatically reset sub-environments when they terminated or truncated, referred to as the autoreset mode or API. As a result, in v1.1, we have added support to the implemented vector environments (`SyncVectorEnv` and `AsyncVectorEnv`) and wrappers for all three possible modes: next-step, same-step and disabled. To know the type of autoreset mode used, it should be specified in the vector environment metadata, `metadata["autoreset_mode"]` as a `gymnasium.vectors.AutoresetMode` enum. For more information on the differences between the autoreset modes and how to use them, read [https://farama.org/Vector-Autoreset-Mode](https://farama.org/Vector-Autoreset-Mode).

In addition, we’ve added several helpful features

* In Gymnasium v0.25, we added masking for spaces, `space.sample(mask=...)`, to logically mask out possible samples from spaces. [https://github.com/Farama-Foundation/Gymnasium/pull/1310](https://github.com/Farama-Foundation/Gymnasium/pull/1310) adds probability masking for each space with `space.sample(probability=...)` to specify the probability of each sample, which is helpful for RL policies that output a probability distribution of actions.
* For MuJoCo environments, users have the option to render the robot with RGB images or depth-based images. Previously, it was only possible to access only the RGB or depth rendering. Gymnasium v1.1 adds RGBD rendering that outputs both the RGB and depth-based image as a single output.
* In Gymnasium v1.0, we improve the conversion wrappers between `jax`, `torch` and `numpy` with `JaxToTorch`, `JaxToNumpy`, `NumpyToTorch`, etc. In v1.1, we’ve improved the wrappers to work with rendering and to be compatible with the full dlpack API.

#### New Features

* Space sampling with probability masks by @mariojerez ([https://github.com/Farama-Foundation/Gymnasium/pull/1310](https://github.com/Farama-Foundation/Gymnasium/pull/1310))
* Add rgb + depth rendering to mujoco by @DavidPL1 ([https://github.com/Farama-Foundation/Gymnasium/pull/1229](https://github.com/Farama-Foundation/Gymnasium/pull/1229))
* Add Render Support for `JaxToNumpy`, `JaxToTorch` and `NumpyToTorch` by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1306](https://github.com/Farama-Foundation/Gymnasium/pull/1306))
* Add full support for dlpack API by @amacati ([https://github.com/Farama-Foundation/Gymnasium/pull/1299](https://github.com/Farama-Foundation/Gymnasium/pull/1299))
* Enable the StickyAction wrapper to repeat the old action for more than 1 step by @sparisi ([https://github.com/Farama-Foundation/Gymnasium/pull/1240](https://github.com/Farama-Foundation/Gymnasium/pull/1240))
* Add `wrappers.vector.TransformObs/Action` support for a single obs/action space argument by @howardh ([https://github.com/Farama-Foundation/Gymnasium/pull/1288](https://github.com/Farama-Foundation/Gymnasium/pull/1288))
* Improve ‘set_wrapper_attr’ for wrappers to modify how variables are updated by @duburcqa ([https://github.com/Farama-Foundation/Gymnasium/pull/1294](https://github.com/Farama-Foundation/Gymnasium/pull/1294))
* Allow `AtariPreprocessing` to support non-square observations by @li-plus ([https://github.com/Farama-Foundation/Gymnasium/pull/1312](https://github.com/Farama-Foundation/Gymnasium/pull/1312))
* Improve `Wrapper` and `VectorWrapper` error checking by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1260](https://github.com/Farama-Foundation/Gymnasium/pull/1260))

#### Bug Fixes

* Fix `get_wrapper_attr` / `set_wrapper_attr` for edge case by @duburcqa ([https://github.com/Farama-Foundation/Gymnasium/pull/1293](https://github.com/Farama-Foundation/Gymnasium/pull/1293))
* Add width and height check for MujocoRenderer to help error checking by @Beanpow ([https://github.com/Farama-Foundation/Gymnasium/pull/1230](https://github.com/Farama-Foundation/Gymnasium/pull/1230))
* Fix CarRacing-v3 with discrete actions by @Sebastian-Griesbach ([https://github.com/Farama-Foundation/Gymnasium/pull/1253](https://github.com/Farama-Foundation/Gymnasium/pull/1253))
* Fix Mujoco Rendering for `rgb_array` that is upside down by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1264](https://github.com/Farama-Foundation/Gymnasium/pull/1264))
* Revert `OrderedDict` key ordering in `Dict` space by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1291](https://github.com/Farama-Foundation/Gymnasium/pull/1291))
* `wrappers.vector.NumpyToTorch` doesn’t require `jax` to work by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1308](https://github.com/Farama-Foundation/Gymnasium/pull/1308))
* Prevented accidental alteration of `env_spec_kwargs` in `make_vec` by @TimSchneider42 ([https://github.com/Farama-Foundation/Gymnasium/pull/1304](https://github.com/Farama-Foundation/Gymnasium/pull/1304))
* Quit Pygame when cliffwalking environment is closed by @sjmikler ([https://github.com/Farama-Foundation/Gymnasium/pull/1297](https://github.com/Farama-Foundation/Gymnasium/pull/1297))
* Add `TimeAwareObservation` support for environments without a `spec` by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1289](https://github.com/Farama-Foundation/Gymnasium/pull/1289))
* Improve the error message when ending the MuJoCo renderer without calling `env.close` by @a-ayesh ([https://github.com/Farama-Foundation/Gymnasium/pull/1283](https://github.com/Farama-Foundation/Gymnasium/pull/1283))

#### Documentation Changes

* Fixed typo in blackjack for the values sampled, 2-10 instead of 2-9 by @artemmiyy ([https://github.com/Farama-Foundation/Gymnasium/pull/1250](https://github.com/Farama-Foundation/Gymnasium/pull/1250))
* Added some popular third-party beginner tutorials by @godsboy404 ([https://github.com/Farama-Foundation/Gymnasium/pull/1271](https://github.com/Farama-Foundation/Gymnasium/pull/1271))
* Update documentation for reward scaling wrappers by @keraJLi ([https://github.com/Farama-Foundation/Gymnasium/pull/1285](https://github.com/Farama-Foundation/Gymnasium/pull/1285))

Thanks to the 31 new contributors that contributed to this release with the **Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v1.0.0…v1.1.0](https://github.com/Farama-Foundation/Gymnasium/compare/v1.0.0...v1.1.0)

## v1.0.0

*Released on 2024-10-08 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.0.0) - [PyPI](https://pypi.org/project/gymnasium/1.0.0/)*

### v1.0.0 release notes

Over the last few years, the volunteer team behind Gym and Gymnasium has worked to fix bugs, improve the documentation, add new features, and change the API where appropriate so that the benefits outweigh the costs. This is the complete release of `v1.0.0`, which will be the end of this road to change the project’s central API (`Env`, `Space`, `VectorEnv`). In addition, the release has included over 200 PRs since `0.29.1`, with many bug fixes, new features, and improved documentation. So, thank you to all the volunteers for their hard work that has made this possible. For the rest of these release notes, we include sections of core API changes, ending with the additional new features, bug fixes, deprecation and documentation changes included.

Finally, we have published a paper on Gymnasium, discussing its overall design decisions and more at [https://arxiv.org/abs/2407.17032](https://arxiv.org/abs/2407.17032), which can be cited using the following:

```default
@misc{towers2024gymnasium,
      title={Gymnasium: A Standard Interface for Reinforcement Learning Environments}, 
      author={Mark Towers and Ariel Kwiatkowski and Jordan Terry and John U. Balis and Gianluca De Cola and Tristan Deleu and Manuel Goulão and Andreas Kallinteris and Markus Krimmel and Arjun KG and Rodrigo Perez-Vicente and Andrea Pierré and Sander Schulhoff and Jun Jet Tai and Hannah Tan and Omar G. Younis},
      year={2024},
      eprint={2407.17032},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2407.17032}, 
}
```

#### Removing The Plugin System

Within Gym v0.23+ and Gymnasium v0.26 to v0.29, an undocumented feature for registering external environments behind the scenes has been removed. For users of [Atari (ALE)](https://github.com/Farama-Foundation/Arcade-Learning-Environment), [Minigrid](https://github.com/farama-Foundation/minigrid) or [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv), then users could previously use the following code:

```default
import gymnasium as gym

env = gym.make("ALE/Pong-v5")
```

Despite Atari never being imported (i.e., `import ale_py`), users can still create an Atari environment. This feature has been removed in `v1.0.0`, which will require users to update to

```default
import gymnasium as gym
import ale_py

gym.register_envs(ale_py)  # optional, helpful for IDEs or pre-commit

env = gym.make("ALE/Pong-v5")
```

Alternatively, users can use the following structure, `module_name:env_id, ' so that the module is imported first before the environment is created. e.g., `ale_py:ALE/Pong-v5\`.

```default
import gymnasium as gym

env = gym.make("ale_py:ALE/Pong-v5")
```

To help users with IDEs (e.g., VSCode, PyCharm), when importing modules to register environments (e.g., `import ale_py`) this can cause the IDE (and pre-commit isort / black / flake8) to believe that the import is pointless and should be removed. Therefore, we have introduced `gymnasium.register_envs` as a no-op function (the function literally does nothing) to make the IDE believe that something is happening and the import statement is required.

#### Vector Environments

To increase the sample speed of an environment, vectorizing is one of the easiest ways to sample multiple instances of the same environment simultaneously. Gym and Gymnasium provide the `VectorEnv` as a base class for this, but one of its issues has been that it inherited `Env`. This can cause particular issues with type checking (the return type of `step` is different for `Env` and `VectorEnv`), testing the environment type (`isinstance(env, Env)` can be true for vector environments despite the two acting differently) and finally wrappers (some Gym and Gymnasium wrappers supported Vector environments, but there are no clear or consistent API for determining which do or don’t). Therefore, we have separated out `Env` and `VectorEnv` to not inherit from each other.

In implementing the new separate `VectorEnv` class, we have tried to minimize the difference between code using `Env` and `VectorEnv` along with making it more generic in places. The class contains the same attributes and methods as `Env` in addition to the attributes `num_envs: int`, `single_action_space: gymnasium.Space` and `single_observation_space: gymnasium.Space`. Further, we have removed several functions from `VectorEnv` that are not needed for all vector implementations: `step_async`, `step_wait`, `reset_async`, `reset_wait`, `call_async` and `call_wait`. This change now allows users to write their own custom vector environments, v1.0.0 includes an example vector cartpole environment that runs thousands of times faster written solely with NumPy than using Gymnasium’s Sync vector environment.

To allow users to create vectorized environments easily, we provide `gymnasium.make_vec` as a vectorized equivalent of `gymnasium.make`. As there are multiple different vectorization options (“sync”, “async”, and a custom class referred to as “vector_entry_point”), the argument `vectorization_mode` selects how the environment is vectorized. This defaults to `None` such that if the environment has a vector entry point for a custom vector environment implementation, this will be utilized first (currently, Cartpole is the only environment with a vector entry point built into Gymnasium). Otherwise, the synchronous vectorizer is used (previously, the Gym and Gymnasium `vector.make` used asynchronous vectorizer as default). For more information, see the function [docstring](https://gymnasium.farama.org/main/api/registry/#gymnasium.make_vec). We are excited to see other projects utilize this option to make creating their environments easier.

```default
env = gym.make("CartPole-v1")
env = gym.wrappers.ClipReward(env, min_reward=-1, max_reward=3)

envs = gym.make_vec("CartPole-v1", num_envs=3)
envs = gym.wrappers.vector.ClipReward(envs, min_reward=-1, max_reward=3)
```

Due to this split of `Env` and `VectorEnv`, there are now `Env` only wrappers and `VectorEnv` only wrappers in `gymnasium.wrappers` and `gymnasium.wrappers.vector` respectively. Furthermore, we updated the names of the base vector wrappers from `VectorEnvWrapper` to `VectorWrapper` and added `VectorObservationWrapper`, `VectorRewardWrapper` and `VectorActionWrapper` classes. See the [vector wrapper](https://gymnasium.farama.org/main/api/vector/wrappers/) page for new information.

To increase the efficiency of vector environments, autoreset is a common feature that allows sub-environments to reset without requiring all sub-environments to finish before resetting them all. Previously in Gym and Gymnasium, auto-resetting was done on the same step as the environment episode ends, such that the final observation and info would be stored in the step’s info, i.e., `info["final_observation"]` and `info[“final_info”]` and standard obs and info containing the sub-environment’s reset observation and info. Thus, accurately sampling observations from a vector environment required the following code (note the need to extract the `infos["next_obs"][j]` if the sub-environment was terminated or truncated). Additionally, for on-policy algorithms that use rollout would require an additional forward pass to compute the correct next observation (this is often not done as an optimization assuming that environments only terminate, not truncate).

```default
replay_buffer = []
obs, _ = envs.reset()
for _ in range(total_timesteps):
    next_obs, rewards, terminations, truncations, infos = envs.step(envs.action_space.sample())

    for j in range(envs.num_envs):
        if not (terminations[j] or truncations[j]):
            replay_buffer.append((
                obs[j], rewards[j], terminations[j], truncations[j], next_obs[j]
            ))
        else:
            replay_buffer.append((
                obs[j], rewards[j], terminations[j], truncations[j], infos["next_obs"][j]
            ))

    obs = next_obs
```

However, over time, the development team has recognized the inefficiency of this approach (primarily due to the extensive use of a Python dictionary) and the annoyance of having to extract the final observation to train agents correctly, for [example](https://github.com/vwxyzjn/cleanrl/blob/c37a3ec4ef8d33ab7c8a69d4d2714e3817739365/cleanrl/dqn.py#L174). Therefore, in v1.0.0, we are modifying autoreset to align with specialized vector-only projects like [EnvPool](https://github.com/sail-sg/envpool) and [SampleFactory](https://github.com/alex-petrenko/sample-factory) where the sub-environment’s doesn’t reset until the next step. As a result, the following changes are required when sampling:

```default
replay_buffer = []
obs, _ = envs.reset()
autoreset = np.zeros(envs.num_envs)
for _ in range(total_timesteps):
    next_obs, rewards, terminations, truncations, _ = envs.step(envs.action_space.sample())

    for j in range(envs.num_envs):
        if not autoreset[j]:
            replay_buffer.append((
                obs[j], rewards[j], terminations[j], truncations[j], next_obs[j]
            ))

    obs = next_obs
    autoreset = np.logical_or(terminations, truncations)
```

For on-policy rollout, to account for the autoreset requires masking the error for the first observation in a new episode (`done[t+1]`) to prevent computing the error between the last and first observations of episodes.

Finally, we have improved `AsyncVectorEnv.set_attr` and `SyncVectorEnv.set_attr` functions to use the `Wrapper.set_wrapper_attr` to allow users to set variables anywhere in the environment stack if it already exists. Previously, this was not possible and users could only modify the variable in the “top” wrapper on the environment stack, importantly not the actual environment itself.

#### Wrappers

Previously, some wrappers could support both environment and vector environments, however, this was not standardized, and was unclear which wrapper did and didn’t support vector environments. For v1.0.0, with separating `Env` and `VectorEnv` to no longer inherit from each other (read more in the vector section), the wrappers in `gymnasium.wrappers` will only support standard environments and wrappers in `gymnasium.wrappers.vector` contains the provided specialized vector wrappers (most but not all wrappers are supported, please raise a feature request if you require it).

In v0.29, we deprecated the `Wrapper.__getattr__` function to be replaced by `Wrapper.get_wrapper_attr`, providing access to variables anywhere in the environment stack. In v1.0.0, we have added `Wrapper.set_wrapper_attr` as an equivalent function for setting a variable anywhere in the environment stack if it already exists; otherwise the variable is assigned to the top wrapper.

Most significantly, we have removed, renamed, and added several wrappers listed below.

* Removed wrappers
  - `monitoring.VideoRecorder` - The replacement wrapper is `RecordVideo`
  - `StepAPICompatibility` - We expect all Gymnasium environments to use the terminated / truncated step API, therefore, users shouldn’t need the `StepAPICompatibility` wrapper. [Shimmy](https://shimmy.farama.org/) includes a compatibility environment to convert gym-api environments for gymnasium.
* Renamed wrappers (We wished to make wrappers consistent in naming. Therefore, we have removed “Wrapper” from all wrappers and included “Observation”, “Action” and “Reward” within wrapper names where appropriate)
  - `AutoResetWrapper` -> `Autoreset`
  - `FrameStack` -> `FrameStackObservation`
  - `PixelObservationWrapper` -> `AddRenderObservation`
* Moved wrappers (All vector wrappers are in `gymnasium.wrappers.vector`)
  - `VectorListInfo` -> `vector.DictInfoToList`
* Added wrappers
  - `DelayObservation` - Adds a delay to the next observation and reward
  - `DtypeObservation` - Modifies the dtype of an environment’s observation space
  - `MaxAndSkipObservation` - Will skip `n` observations and will max over the last 2 observations, inspired by the Atari environment heuristic for other environments
  - `StickyAction` - Random repeats actions with a probability for a step returning the final observation and sum of rewards over steps. Inspired by Atari environment heuristics
  - `JaxToNumpy` - Converts a Jax-based environment to use Numpy-based input and output data for `reset`, `step`, etc
  - `JaxToTorch` - Converts a Jax-based environment to use PyTorch-based input and output data for `reset`, `step`, etc
  - `NumpyToTorch` - Converts a Numpy-based environment to use PyTorch-based input and output data for `reset`, `step`, etc

For all wrappers, we have added example code documentation and a changelog to help future researchers understand any changes made. See the following [page](https://gymnasium.farama.org/main/api/wrappers/misc_wrappers/#gymnasium.wrappers.TimeLimit) for an example.

#### Functional Environments

One of the substantial advantages of Gymnasium’s `Env` is it generally requires minimal information about the underlying environment specifications; however, this can make applying such environments to planning, search algorithms, and theoretical investigations more difficult. We are proposing `FuncEnv` as an alternative definition to `Env` which is closer to a Markov Decision Process definition, exposing more functions to the user, including the observation, reward, and termination functions along with the environment’s raw state as a single object.

```default
from typing import Any
import gymnasium as gym
from gymnasium.functional import StateType, ObsType, ActType, RewardType, TerminalType, Params

class ExampleFuncEnv(gym.functional.FuncEnv):
  def initial(self, rng: Any, params: Params | None = None) -> StateType:
    ...
  def transition(self, state: StateType, action: ActType, rng: Any, params: Params | None = None) -> StateType:
    ...
  def observation(self, state: StateType, rng: Any, params: Params | None = None) -> ObsType:
    ...
  def reward(
      self, state: StateType, action: ActType, next_state: StateType, rng: Any, params: Params | None = None
  ) -> RewardType:
    ...
  def terminal(self, state: StateType, rng: Any, params: Params | None = None) -> TerminalType:
    ...
```

`FuncEnv` requires that `initial` and `transition` functions return a new state given its inputs as a partial implementation of `Env.step` and `Env.reset`. As a result, users can sample (and save) the next state for a range of inputs to use with planning, searching, etc. Given a state, `observation`, `reward`, and `terminal` provide users explicit definitions to understand how each can affect the environment’s output.

#### Collecting Seeding Values

It was possible to seed with both environments and spaces with `None` to use a random initial seed value, however it wouldn’t be possible to know what these initial seed values were. We have addressed this for `Space.seed` and `reset.seed` in [https://github.com/Farama-Foundation/Gymnasium/pull/1033](https://github.com/Farama-Foundation/Gymnasium/pull/1033) and [https://github.com/Farama-Foundation/Gymnasium/pull/889](https://github.com/Farama-Foundation/Gymnasium/pull/889). Additionally, for `Space.seed`, we have changed the return type to be specialized for each space such that the following code will work for all spaces.

```default
seeded_values = space.seed(None)
initial_samples = [space.sample() for _ in range(10)]

reseed_values = space.seed(seeded_values)
reseed_samples = [space.sample() for _ in range(10)]

assert seeded_values == reseed_values
assert initial_samples == reseed_samples
```

Additionally, for environments, we have added a new `np_random_seed` attribute that will store the most recent `np_random` seed value from `reset(seed=seed)`.

##### Environment Version Changes

* It was discovered recently that the MuJoCo-based Pusher was not compatible with `mujoco>= 3` as the model’s density for the block that the agent had to push was lighter than air. This obviously began to cause issues for users with `mujoco>= 3` and Pusher. Therefore, we are disabled the `v4` environment with `mujoco>= 3` and updated to the model in MuJoCo `v5` that produces more expected behavior like `v4` and `mujoco< 3` ([https://github.com/Farama-Foundation/Gymnasium/pull/1019](https://github.com/Farama-Foundation/Gymnasium/pull/1019)).
* New v5 MuJoCo environments as a follow-up to v4 environments added two years ago, fixing consistencies, adding new features and updating the documentation ([https://github.com/Farama-Foundation/Gymnasium/pull/572](https://github.com/Farama-Foundation/Gymnasium/pull/572)). Additionally, we have decided to mark the mujoco-py based (v2 and v3) environments as deprecated and plan to remove them from Gymnasium in future ([https://github.com/Farama-Foundation/Gymnasium/pull/926](https://github.com/Farama-Foundation/Gymnasium/pull/926)).
* Lunar Lander version increased from v2 to v3 due to two bug fixes. The first fixes the determinism of the environment such that the world object was not completely destroyed on reset causing non-determinism in particular cases ([https://github.com/Farama-Foundation/Gymnasium/pull/979](https://github.com/Farama-Foundation/Gymnasium/pull/979)). Second, the wind generation (by default turned off) was not randomly generated by each reset, therefore, we have updated this to gain statistical independence between episodes ([https://github.com/Farama-Foundation/Gymnasium/pull/959](https://github.com/Farama-Foundation/Gymnasium/pull/959)).
* CarRacing version increased from v2 to v3 to change how the environment ends such that when the agent completes the track then the environment will terminate not truncate.
* We have remove `pip install "gymnasium[accept-rom-license]"` as `ale-py>=0.9` now comes packaged with the roms meaning that users don’t need to install the atari roms separately with `autoroms`.

#### Additional Bug Fixes

* `spaces.Box` would allow low and high values outside the dtype’s range, which could result in some very strange edge cases that were very difficult to detect by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/774](https://github.com/Farama-Foundation/Gymnasium/pull/774))
* Limit the cython version for `gymnasium[mujoco-py]` due to `cython==3` issues by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/616](https://github.com/Farama-Foundation/Gymnasium/pull/616))
* Fix mujoco rendering with custom width values by @logan-dunbar ([https://github.com/Farama-Foundation/Gymnasium/pull/634](https://github.com/Farama-Foundation/Gymnasium/pull/634))
* Fix environment checker to correctly report infinite bounds by @chrisyeh96 ([https://github.com/Farama-Foundation/Gymnasium/pull/708](https://github.com/Farama-Foundation/Gymnasium/pull/708))
* Fix type hint for `register(kwargs)` from `**kwargs` to `kwargs: dict | None = None` by @younik ([https://github.com/Farama-Foundation/Gymnasium/pull/788](https://github.com/Farama-Foundation/Gymnasium/pull/788))
* Fix registration in `AsyncVectorEnv` for custom environments by @RedTachyon ([https://github.com/Farama-Foundation/Gymnasium/pull/810](https://github.com/Farama-Foundation/Gymnasium/pull/810))
* Remove `mujoco-py` import error for v4+ MuJoCo environments by @MischaPanch
  ([https://github.com/Farama-Foundation/Gymnasium/pull/934](https://github.com/Farama-Foundation/Gymnasium/pull/934))
* Fix reading shared memory for `Tuple` and `Dict` spaces ([https://github.com/Farama-Foundation/Gymnasium/pull/941](https://github.com/Farama-Foundation/Gymnasium/pull/941))
* Fix `Multidiscrete.from_jsonable` on windows ([https://github.com/Farama-Foundation/Gymnasium/pull/932](https://github.com/Farama-Foundation/Gymnasium/pull/932))
* Remove `play` rendering normalization ([https://github.com/Farama-Foundation/Gymnasium/pull/956](https://github.com/Farama-Foundation/Gymnasium/pull/956))
* Fix non-used device argument in `to_torch` conversion by @mantasu ([https://github.com/Farama-Foundation/Gymnasium/pull/1107](https://github.com/Farama-Foundation/Gymnasium/pull/1107))
* Fix torch to numpy conversion when on GPU by @mantasu ([https://github.com/Farama-Foundation/Gymnasium/pull/1109](https://github.com/Farama-Foundation/Gymnasium/pull/1109))

#### Additional new features

* Added Python 3.12 and NumPy 2.0 support by @RedTachyon in [https://github.com/Farama-Foundation/Gymnasium/pull/1094](https://github.com/Farama-Foundation/Gymnasium/pull/1094)
* Add support in MuJoCo human rendering to change the size of the viewing window by @logan-dunbar ([https://github.com/Farama-Foundation/Gymnasium/pull/635](https://github.com/Farama-Foundation/Gymnasium/pull/635))
* Add more control in MuJoCo rendering over offscreen dimensions and scene geometries by @guyazran ([https://github.com/Farama-Foundation/Gymnasium/pull/731](https://github.com/Farama-Foundation/Gymnasium/pull/731))
* Add stack trace reporting to `AsyncVectorEnv` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/1119](https://github.com/Farama-Foundation/Gymnasium/pull/1119)
* Add support to handle `NamedTuples` in `JaxToNumpy`, `JaxToTorch` and `NumpyToTorch` by @RogerJL ([https://github.com/Farama-Foundation/Gymnasium/pull/789](https://github.com/Farama-Foundation/Gymnasium/pull/789)) and @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/811](https://github.com/Farama-Foundation/Gymnasium/pull/811))
* Add `padding_type` parameter to `FrameSkipObservation` to select the padding observation by @jamartinh ([https://github.com/Farama-Foundation/Gymnasium/pull/830](https://github.com/Farama-Foundation/Gymnasium/pull/830))
* Add render check to `check_environments_match` by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/748](https://github.com/Farama-Foundation/Gymnasium/pull/748))
* Add a new `OneOf` space that provides exclusive unions of spaces by @RedTachyon and @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/812](https://github.com/Farama-Foundation/Gymnasium/pull/812))
* Update `Dict.sample` to use standard Python dicts rather than `OrderedDict` due to dropping Python 3.7 support by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/977](https://github.com/Farama-Foundation/Gymnasium/pull/977))
* Jax environment return jax data rather than numpy data by @RedTachyon and @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/817](https://github.com/Farama-Foundation/Gymnasium/pull/817))
* Add `wrappers.vector.HumanRendering` and remove human rendering from `CartPoleVectorEnv` by @pseudo-rnd-thoughts and @TimSchneider42 ([https://github.com/Farama-Foundation/Gymnasium/pull/1013](https://github.com/Farama-Foundation/Gymnasium/pull/1013))
* Add more helpful error messages if users use a mixture of Gym and Gymnasium by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/957](https://github.com/Farama-Foundation/Gymnasium/pull/957))
* Add `sutton_barto_reward` argument for `CartPole` that changes the reward function to not return 1 on terminating states by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/958](https://github.com/Farama-Foundation/Gymnasium/pull/958))
* Add `visual_options` rendering argument for MuJoCo environments by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/965](https://github.com/Farama-Foundation/Gymnasium/pull/965))
* Add `exact` argument to `utlis.env_checker.data_equivilance` by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/924](https://github.com/Farama-Foundation/Gymnasium/pull/924))
* Update `wrapper.NormalizeObservation` observation space and change observation to `float32` by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/978](https://github.com/Farama-Foundation/Gymnasium/pull/978))
* Catch exception during `env.spec` if kwarg is unpickleable by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/982](https://github.com/Farama-Foundation/Gymnasium/pull/982))
* Improving ImportError for Box2D by @turbotimon ([https://github.com/Farama-Foundation/Gymnasium/pull/1009](https://github.com/Farama-Foundation/Gymnasium/pull/1009))
* Add an option for a tuple of (int, int) screen-size in AtariPreprocessing wrapper by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/1105](https://github.com/Farama-Foundation/Gymnasium/pull/1105))
* Add `is_slippery` option for cliffwalking environment by @CloseChoice ([https://github.com/Farama-Foundation/Gymnasium/pull/1087](https://github.com/Farama-Foundation/Gymnasium/pull/1087))
* Update `RescaleAction` and `RescaleObservation` to support `np.inf` bounds by @TimSchneider42 ([https://github.com/Farama-Foundation/Gymnasium/pull/1095](https://github.com/Farama-Foundation/Gymnasium/pull/1095))
* Update determinism check for `env.reset(seed=42); env.reset()` by @qgallouedec ([https://github.com/Farama-Foundation/Gymnasium/pull/1086](https://github.com/Farama-Foundation/Gymnasium/pull/1086))
* Refactor mujoco to remove `BaseMujocoEnv` class by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/1075](https://github.com/Farama-Foundation/Gymnasium/pull/1075))

#### Deprecation

* Remove unnecessary error classes in error.py by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/801](https://github.com/Farama-Foundation/Gymnasium/pull/801))
* Stop exporting MuJoCo v2 environment classes from `gymnasium.envs.mujoco` by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/827](https://github.com/Farama-Foundation/Gymnasium/pull/827))
* Remove deprecation warning from PlayPlot by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/800](https://github.com/Farama-Foundation/Gymnasium/pull/800))

#### Documentation changes

* Updated the custom environment tutorial for v1.0.0 by @kir0ul ([https://github.com/Farama-Foundation/Gymnasium/pull/709](https://github.com/Farama-Foundation/Gymnasium/pull/709))
* Add swig to installation instructions for Box2D by @btjanaka ([https://github.com/Farama-Foundation/Gymnasium/pull/683](https://github.com/Farama-Foundation/Gymnasium/pull/683))
* Add tutorial Load custom quadruped robot environments using `Gymnasium/MuJoCo/Ant-v5` framework by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/838](https://github.com/Farama-Foundation/Gymnasium/pull/838))
* Add a third-party tutorial page to list tutorials written and hosted on other websites by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/867](https://github.com/Farama-Foundation/Gymnasium/pull/867))
* Add more introductory pages by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/791](https://github.com/Farama-Foundation/Gymnasium/pull/791))
* Add figures for each MuJoCo environment representing their action space by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/762](https://github.com/Farama-Foundation/Gymnasium/pull/762))
* Fix the documentation on blackjack’s starting state by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/893](https://github.com/Farama-Foundation/Gymnasium/pull/893))
* Update Taxi environment documentation to clarify starting state definition by @britojr in [https://github.com/Farama-Foundation/Gymnasium/pull/1120](https://github.com/Farama-Foundation/Gymnasium/pull/1120)
* Fix the documentation on Frozenlake and Cliffwalking’s position by @PierreCounathe ([https://github.com/Farama-Foundation/Gymnasium/pull/695](https://github.com/Farama-Foundation/Gymnasium/pull/695))
* Update the classic control environment’s `__init__` and `reset` arguments by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/898](https://github.com/Farama-Foundation/Gymnasium/pull/898))

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.1…v1.0.0](https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.1...v1.0.0)

## 1.0.0a2: v1.0.0 alpha 2

*Released on 2024-05-21 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.0.0a2) - [PyPI](https://pypi.org/project/gymnasium/1.0.0a2/)*

This is our second alpha version which we hope to be the last before the full Gymnasium v1.0.0 release. We summarise the key changes, bug fixes and new features added in this alpha version.

### Key Changes

#### Atari environments

[ale-py](https://github.com/Farama-Foundation/Arcade-Learning-Environment) that provides the Atari environments has been updated in v0.9.0 to use Gymnasium as the API backend. Furthermore, the pip install contains the ROMs so all that should be necessary for installing Atari will be `pip install “gymnasium[atari]”` (as a result, `gymnasium[accept-rom-license]` has been removed). A reminder that for Gymnasium v1.0 to register the external environments (e.g., `ale-py`), you will be required to `import ale_py` before creating any of the Atari environments.

#### Collecting seeding values

It was possible to seed with both environments and spaces with `None` to use a random initial seed value however it wouldn’t be possible to know what these initial seed values were. We have addressed for this `Space.seed` and `reset.seed` in [https://github.com/Farama-Foundation/Gymnasium/pull/1033](https://github.com/Farama-Foundation/Gymnasium/pull/1033) and [https://github.com/Farama-Foundation/Gymnasium/pull/889](https://github.com/Farama-Foundation/Gymnasium/pull/889). For `Space.seed`, we have changed the return type to be specialised for each space such that the following code will work for all spaces.

```default
seeded_values = space.seed(None)
initial_samples = [space.sample() for _ in range(10)]

reseed_values = space.seed(seeded_values)
reseed_samples = [space.sample() for _ in range(10)]

assert seeded_values == reseed_values
assert initial_samples == reseed_samples
```

Additionally, for environments, we have added a new `np_random_seed` attribute that will store the most recent `np_random` seed value from `reset(seed=seed)`.

#### Environment Version changes

* It was discovered recently that the mujoco-based pusher was not compatible with MuJoCo `>= 3` due to bug fixes that found the model density for a block that the agent had to push was the density of air. This obviously began to cause issues for users with MuJoCo v3+ and Pusher. Therefore, we are disabled the `v4` environment with MuJoCo `>= 3` and updated to the model in MuJoCo `v5` that produces more expected behaviour like `v4` and MuJoCo `< 3` ([https://github.com/Farama-Foundation/Gymnasium/pull/1019](https://github.com/Farama-Foundation/Gymnasium/pull/1019)).
* Alpha 2 includes new v5 MuJoCo environments as a follow-up to v4 environments added two years ago, fixing consistencies, adding new features and updating the documentation. We have decided to mark the MuJoCo-py (v2 and v3) environments as deprecated and plan to remove them from Gymnasium in future ([https://github.com/Farama-Foundation/Gymnasium/pull/926](https://github.com/Farama-Foundation/Gymnasium/pull/926)).
* Lunar Lander version increased from v2 to v3 due to two bug fixes. The first fixes the determinism of the environment such that the world object was not completely destroyed on reset causing non-determinism in particular cases ([https://github.com/Farama-Foundation/Gymnasium/pull/979](https://github.com/Farama-Foundation/Gymnasium/pull/979)). Second, the wind generation (by default turned off) was not randomly generated by each reset, therefore, we have updated this to gain statistical independence between episodes ([https://github.com/Farama-Foundation/Gymnasium/pull/959](https://github.com/Farama-Foundation/Gymnasium/pull/959)).

#### Box Samples

It was discovered that the `spaces.Box` would allow low and high values outside the dtype’s range ([https://github.com/Farama-Foundation/Gymnasium/pull/774](https://github.com/Farama-Foundation/Gymnasium/pull/774)) which could result in some very strange edge cases that were very difficult to detect. We hope that these changes improve debugging and detecting invalid inputs to the space, however, let us know if your environment raises issues related to this.

### Bug Fixes

* Updates `CartPoleVectorEnv` for the new autoreset API ([https://github.com/Farama-Foundation/Gymnasium/pull/915](https://github.com/Farama-Foundation/Gymnasium/pull/915))
* Fixed `wrappers.vector.RecordEpisodeStatistics` episode length computation from new autoreset api ([https://github.com/Farama-Foundation/Gymnasium/pull/1018](https://github.com/Farama-Foundation/Gymnasium/pull/1018))
* Remove `mujoco-py` import error for v4+ MuJoCo environments ([https://github.com/Farama-Foundation/Gymnasium/pull/934](https://github.com/Farama-Foundation/Gymnasium/pull/934))
* Fix `make_vec(**kwargs)` not being passed to vector entry point envs ([https://github.com/Farama-Foundation/Gymnasium/pull/952](https://github.com/Farama-Foundation/Gymnasium/pull/952))
* Fix reading shared memory for `Tuple` and `Dict` spaces ([https://github.com/Farama-Foundation/Gymnasium/pull/941](https://github.com/Farama-Foundation/Gymnasium/pull/941))
* Fix `Multidiscrete.from_jsonable` for windows ([https://github.com/Farama-Foundation/Gymnasium/pull/932](https://github.com/Farama-Foundation/Gymnasium/pull/932))
* Remove `play` rendering normalisation ([https://github.com/Farama-Foundation/Gymnasium/pull/956](https://github.com/Farama-Foundation/Gymnasium/pull/956))

### New Features

* Added Python 3.12 support
* Add a new `OneOf` space that provides exclusive unions of spaces ([https://github.com/Farama-Foundation/Gymnasium/pull/812](https://github.com/Farama-Foundation/Gymnasium/pull/812))
* Update `Dict.sample` to use standard Python dicts rather than `OrderedDict` due to dropping Python 3.7 support ([https://github.com/Farama-Foundation/Gymnasium/pull/977](https://github.com/Farama-Foundation/Gymnasium/pull/977))
* Jax environment return jax data rather than numpy data ([https://github.com/Farama-Foundation/Gymnasium/pull/817](https://github.com/Farama-Foundation/Gymnasium/pull/817))
* Add `wrappers.vector.HumanRendering` and remove human rendering from `CartPoleVectorEnv` ([https://github.com/Farama-Foundation/Gymnasium/pull/1013](https://github.com/Farama-Foundation/Gymnasium/pull/1013))
* Add more helpful error messages if users use a mixture of Gym and Gymnasium ([https://github.com/Farama-Foundation/Gymnasium/pull/957](https://github.com/Farama-Foundation/Gymnasium/pull/957))
* Add  `sutton_barto_reward` argument for `CartPole` that changes the reward function to not return 1 on terminating states ([https://github.com/Farama-Foundation/Gymnasium/pull/958](https://github.com/Farama-Foundation/Gymnasium/pull/958))
* Add `visual_options` rendering argument for MuJoCo environments  ([https://github.com/Farama-Foundation/Gymnasium/pull/965](https://github.com/Farama-Foundation/Gymnasium/pull/965))
* Add `exact` argument to `utlis.env_checker.data_equivilance` ([https://github.com/Farama-Foundation/Gymnasium/pull/924](https://github.com/Farama-Foundation/Gymnasium/pull/924))
* Update `wrapper.NormalizeObservation` observation space and change observation to `float32` ([https://github.com/Farama-Foundation/Gymnasium/pull/978](https://github.com/Farama-Foundation/Gymnasium/pull/978))
* Catch exception during `env.spec` if kwarg is unpickleable ([https://github.com/Farama-Foundation/Gymnasium/pull/982](https://github.com/Farama-Foundation/Gymnasium/pull/982))
* Improving ImportError for Box2D ([https://github.com/Farama-Foundation/Gymnasium/pull/1009](https://github.com/Farama-Foundation/Gymnasium/pull/1009))
* Added metadata field to VectorEnv and VectorWrapper  ([https://github.com/Farama-Foundation/Gymnasium/pull/1006](https://github.com/Farama-Foundation/Gymnasium/pull/1006))
* Fix `make_vec` for sync or async when modifying make arguments ([https://github.com/Farama-Foundation/Gymnasium/pull/1027](https://github.com/Farama-Foundation/Gymnasium/pull/1027))

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v1.0.0a1…v1.0.0a2](https://github.com/Farama-Foundation/Gymnasium/compare/v1.0.0a1...v1.0.0a2) [https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.1…v1.0.0a2](https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.1...v1.0.0a2)

## 1.0.0a1: v1.0.0 alpha1

*Released on 2024-02-13 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v1.0.0a1) - [PyPI](https://pypi.org/project/gymnasium/1.0.0a1/)*

Over the last few years, the volunteer team behind Gym and Gymnasium has worked to fix bugs, improve the documentation, add new features, and change the API where appropriate such that the benefits outweigh the costs. This is the first alpha release of `v1.0.0`, which aims to be the end of this road of changing the project’s API along with containing many new features and improved documentation.

To install v1.0.0a1, you must use `pip install gymnasium==1.0.0a1` or `pip install --pre gymnasium` otherwise, `v0.29.1` will be installed. Similarly, the website will default to v0.29.1’s documentation, which can be changed with the pop-up in the bottom right.

We are really interested in projects testing with these v1.0.0 alphas to find any bugs, missing documentation, or issues with the API changes before we release v1.0 in full.

### Removing the plugin system

Within Gym v0.23+ and Gymnasium v0.26 to v0.29, an undocumented feature that has existed for registering external environments behind the scenes has been removed. For users of [Atari (ALE)](https://github.com/Farama-Foundation/Arcade-Learning-Environment), [Minigrid](https://github.com/farama-Foundation/minigrid) or [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv), then users could use the following code:

```default
import gymnasium as gym

env = gym.make("ALE/Pong-v5")
```

such that despite Atari never being imported (i.e., `import ale_py`), users can still load an Atari environment. This feature has been removed in v1.0.0, which will require users to update to

```default
import gymnasium as gym
import ale_py

gym.register_envs(ale_py)  # optional

env = gym.make("ALE/Pong-v5")
```

Alternatively, users can do the following where the `ale_py`  within the environment id will import the module

```default
import gymnasium as gym

env = gym.make("ale_py:ALE/Pong-v5")  # `module_name:env_id`
```

For users with IDEs (i.e., VSCode, PyCharm), then `import ale_py` can cause the IDE (and pre-commit isort / black / flake8) to believe that the import statement does nothing. Therefore, we have introduced `gymnasium.register_envs` as a no-op function (the function literally does nothing) to make the IDE believe that something is happening and the import statement is required.

Note: ALE-py, Minigrid, and HighwayEnv must be updated to work with Gymnasium v1.0.0, which we hope to complete for all projects affected by alpha 2.

### Vector environments

To increase the sample speed of an environment, vectorizing is one of the easiest ways to sample multiple instances of the same environment simultaneously. Gym and Gymnasium provide the `VectorEnv` as a base class for this, but one of its issues has been that it inherited `Env`. This can cause particular issues with type checking (the return type of `step` is different for `Env` and `VectorEnv`), testing the environment type (`isinstance(env, Env)` can be true for vector environments despite the two actings differently) and finally wrappers (some Gym and Gymnasium wrappers supported Vector environments but there are no clear or consistent API for determining which did or didn’t). Therefore, we have separated out `Env` and `VectorEnv` to not inherit from each other.

In implementing the new separate `VectorEnv` class, we have tried to minimize the difference between code using `Env` and `VectorEnv` along with making it more generic in places. The class contains the same attributes and methods as `Env` along with `num_envs: int`, `single_action_space: gymnasium.Space` and `single_observation_space: gymnasium.Space`. Additionally, we have removed several functions from `VectorEnv` that are not needed for all vector implementations: `step_async`, `step_wait`, `reset_async`, `reset_wait`, `call_async` and `call_wait`. This change now allows users to write their own custom vector environments, v1.0.0a1 includes an example vector cartpole environment that runs thousands of times faster than using Gymnasium’s Sync vector environment.

To allow users to create vectorized environments easily, we provide `gymnasium.make_vec` as a vectorized equivalent of `gymnasium.make`. As there are multiple different vectorization options (“sync”, “async”, and a custom class referred to as “vector_entry_point”), the argument `vectorization_mode` selects how the environment is vectorized. This defaults to `None` such that if the environment has a vector entry point for a custom vector environment implementation, this will be utilized first (currently, Cartpole is the only environment with a vector entry point built into Gymnasium). Otherwise, the synchronous vectorizer is used (previously, the Gym and Gymnasium `vector.make` used asynchronous vectorizer as default). For more information, see the function [docstring](https://gymnasium.farama.org/main/api/registry/#gymnasium.make_vec).

```default
​​env = gym.make("CartPole-v1")
env = gym.wrappers.ClipReward(env, min_reward=-1, max_reward=3)

envs = gym.make_vec("CartPole-v1", num_envs=3)
envs = gym.wrappers.vector.ClipReward(envs, min_reward=-1, max_reward=3)
```

Due to this split of `Env` and `VectorEnv`, there are now `Env` only wrappers and `VectorEnv` only wrappers in `gymnasium.wrappers` and `gymnasium.wrappers.vector` respectively. Furthermore, we updated the names of the base vector wrappers from `VectorEnvWrapper` to `VectorWrapper` and added `VectorObservationWrapper`, `VectorRewardWrapper` and `VectorActionWrapper` classes. See the [vector wrapper](https://gymnasium.farama.org/main/api/vector/wrappers/) page for new information.

To increase the efficiency of vector environment, autoreset is a common feature that allows sub-environments to reset without requiring all sub-environments to finish before resetting them all. Previously in Gym and Gymnasium, auto-resetting was done on the same step as the environment episode ends, such that the final observation and info would be stored in the step’s info, i.e., `info["final_observation"]` and `info[“final_info”]` and standard obs and info containing the sub-environment’s reset observation and info. This required similar general sampling for vectorized environments.

```default
replay_buffer = []
obs, _ = envs.reset()
for _ in range(total_timesteps):
    next_obs, rewards, terminations, truncations, infos = envs.step(envs.action_space.sample())

    for j in range(envs.num_envs):
        if not (terminations[j] or truncations[j]):
            replay_buffer.append((
                obs[j], rewards[j], terminations[j], truncations[j], next_obs[j]
            ))
        else:
            replay_buffer.append((
                obs[j], rewards[j], terminations[j], truncations[j], infos["next_obs"][j]
            ))

    obs = next_obs
```

However, over time, the development team has recognized the inefficiency of this approach (primarily due to the extensive use of a Python dictionary) and the annoyance of having to extract the final observation to train agents correctly, for [example](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py#L200). Therefore, in v1.0.0, we are modifying autoreset to align with specialized vector-only projects like [EnvPool](https://github.com/sail-sg/envpool) and [SampleFactory](https://github.com/alex-petrenko/sample-factory) such that the sub-environment’s doesn’t reset until the next step. As a result, this requires the following changes when sampling. For environments with more complex observation spaces (and action actions) then

```default
replay_buffer = []
obs, _ = envs.reset()
autoreset = np.zeros(envs.num_envs)
for _ in range(total_timesteps):
    next_obs, rewards, terminations, truncations, _ = envs.step(envs.action_space.sample())

    for j in range(envs.num_envs):
        if not autoreset[j]:
            replay_buffer.append((
                obs[j], rewards[j], terminations[j], truncations[j], next_obs[j]
            ))

    obs = next_obs
    autoreset = np.logical_or(terminations, truncations)
```

Finally, we have improved `AsyncVectorEnv.set_attr` and `SyncVectorEnv.set_attr` functions to use the `Wrapper.set_wrapper_attr` to allow users to set variables anywhere in the environment stack if it already exists. Previously, this was not possible and users could only modify the variable in the “top” wrapper on the environment stack, importantly not the actual environment its self.

### Wrappers

Previously, some wrappers could support both environment and vector environments, however, this was not standardized, and was unclear which wrapper did and didn’t support vector environments. For v1.0.0, with separating `Env` and `VectorEnv` to no longer inherit from each other (read more in the vector section), the wrappers in `gymnasium.wrappers` will only support standard environments and wrappers in `gymnasium.wrappers.vector` contains the provided specialized vector wrappers (most but not all wrappers are supported, please raise a feature request if you require it).

In v0.29, we deprecated the `Wrapper.__getattr__` function to be replaced by `Wrapper.get_wrapper_attr`, providing access to variables anywhere in the environment stack. In v1.0.0, we have added `Wrapper.set_wrapper_attr` as an equivalent function for setting a variable anywhere in the environment stack if it already exists; only the variable is set in the top wrapper (or environment).

Most significantly, we have removed, renamed, and added several wrappers listed below.

* Removed wrappers
  - `monitoring.VideoRecorder` - The replacement wrapper is `RecordVideo`
  - `StepAPICompatibility` - We expect all Gymnasium environments to use the terminated / truncated step API, therefore, user shouldn’t need the `StepAPICompatibility` wrapper. [Shimmy](https://shimmy.farama.org/) includes a compatibility environments to convert gym-api environment’s for gymnasium.
* Renamed wrappers (We wished to make wrappers consistent in naming. Therefore, we have removed “Wrapper” from all wrappers and included “Observation”, “Action” and “Reward” within wrapper names where appropriate)
  - `AutoResetWrapper` -> `Autoreset`
  - `FrameStack` -> `FrameStackObservation`
  - `PixelObservationWrapper` -> `AddRenderObservation`
* Moved wrappers (All vector wrappers are in `gymnasium.wrappers.vector`)
  - `VectorListInfo` -> `vector.DictInfoToList`
* Added wrappers
  - `DelayObservation` - Adds a delay to the next observation and reward
  - `DtypeObservation` - Modifies the dtype of an environment’s observation space
  - `MaxAndSkipObservation` - Will skip `n` observations and will max over the last 2 observations, inspired by the Atari environment heuristic for other environments
  - `StickyAction` - Random repeats actions with a probability for a step returning the final observation and sum of rewards over steps. Inspired by Atari environment heuristics
  - `JaxToNumpy` - Converts a Jax-based environment to use Numpy-based input and output data for `reset`, `step`, etc
  - `JaxToTorch` - Converts a Jax-based environment to use PyTorch-based input and output data for `reset`, `step`, etc
  - `NumpyToTorch` - Converts a Numpy-based environment to use PyTorch-based input and output data for `reset`, `step`, etc

For all wrappers, we have added example code documentation and a changelog to help future researchers understand any changes made. See the following [page](https://gymnasium.farama.org/main/api/wrappers/misc_wrappers/#gymnasium.wrappers.TimeLimit) for an example.

### Functional environments

One of the substantial advantages of Gymnasium’s `Env` is it generally requires minimal information about the underlying environment specifications however, this can make applying such environments to planning, search algorithms, and theoretical investigations more difficult. We are proposing `FuncEnv` as an alternative definition to `Env` which is closer to a Markov Decision Process definition, exposing more functions to the user, including the observation, reward, and termination functions along with the environment’s raw state as a single object.

```default
from typing import Any
import gymnasium as gym
from gymnasium.functional import StateType, ObsType, ActType, RewardType, TerminalType, Params

class ExampleFuncEnv(gym.functional.FuncEnv):
  def initial(rng: Any, params: Params | None = None) → StateType
    …
  def transition(state: StateType, action: ActType, rng: Any, params: Params | None = None) → StateType
    …
  def observation(state: StateType, params: Params | None = None) → ObsType
    …
  def reward(
      state: StateType, action: ActType, next_state: StateType, params: Params | None = None
  ) →   RewardType
    …
  def terminal(state: StateType, params: Params | None = None) → TerminalType
    …
```

`FuncEnv` requires that `initial` and `transition` functions to return a new state given its inputs as a partial implementation of `Env.step` and `Env.reset`. As a result, users can sample (and save) the next state for a range of inputs to use with planning, searching, etc. Given a state, `observation`, `reward`, and `terminal` provide users explicit definitions to understand how each can affect the environment’s output.

### Additional bug fixes

* Limit the cython version for `gymnasium[mujoco-py]` due to cython==3 issues by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/616](https://github.com/Farama-Foundation/Gymnasium/pull/616))
* Fix `MuJoCo` environment type issues by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/612](https://github.com/Farama-Foundation/Gymnasium/pull/612))
* Fix mujoco rendering with custom width values by @logan-dunbar ([https://github.com/Farama-Foundation/Gymnasium/pull/634](https://github.com/Farama-Foundation/Gymnasium/pull/634))
* Fix environment checker to correctly report infinite bounds by @chrisyeh96 ([https://github.com/Farama-Foundation/Gymnasium/pull/708](https://github.com/Farama-Foundation/Gymnasium/pull/708))
* Fix type hint for `register(kwargs)` from `**kwargs` to `kwargs: dict | None = None` by @younik ([https://github.com/Farama-Foundation/Gymnasium/pull/788](https://github.com/Farama-Foundation/Gymnasium/pull/788))
* Fix `CartPoleVectorEnv` step counter to be set back to zero on `reset` by @TimSchneider42 ([https://github.com/Farama-Foundation/Gymnasium/pull/886](https://github.com/Farama-Foundation/Gymnasium/pull/886))
* Fix registration for async vector environment for custom environments by @RedTachyon ([https://github.com/Farama-Foundation/Gymnasium/pull/810](https://github.com/Farama-Foundation/Gymnasium/pull/810))

### Additional new features

* New MuJoCo v5 environments (the changes and performance graphs will be included in a separate blog post) by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/572](https://github.com/Farama-Foundation/Gymnasium/pull/572))
* Add support in MuJoCo human rendering to changing the size of the viewing window by @logan-dunbar ([https://github.com/Farama-Foundation/Gymnasium/pull/635](https://github.com/Farama-Foundation/Gymnasium/pull/635))
* Add more control in MuJoCo rendering over offscreen dimensions and scene geometries by @guyazran ([https://github.com/Farama-Foundation/Gymnasium/pull/731](https://github.com/Farama-Foundation/Gymnasium/pull/731))
* Add support to handle `NamedTuples` in `JaxToNumpy`, `JaxToTorch` and `NumpyToTorch` by @RogerJL ([https://github.com/Farama-Foundation/Gymnasium/pull/789](https://github.com/Farama-Foundation/Gymnasium/pull/789)) and @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/811](https://github.com/Farama-Foundation/Gymnasium/pull/811))
* Add `padding_type` parameter to `FrameSkipObservation` to select the padding observation by @jamartinh ([https://github.com/Farama-Foundation/Gymnasium/pull/830](https://github.com/Farama-Foundation/Gymnasium/pull/830))
* Add render check to `check_environments_match` by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/748](https://github.com/Farama-Foundation/Gymnasium/pull/748))

### Deprecation

* Remove unnecessary error classes in error.py by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/801](https://github.com/Farama-Foundation/Gymnasium/pull/801))
* Stop exporting MuJoCo v2 environment classes from `gymnasium.envs.mujoco` by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/827](https://github.com/Farama-Foundation/Gymnasium/pull/827))
* Remove deprecation warning from PlayPlot by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/800](https://github.com/Farama-Foundation/Gymnasium/pull/800))

### Documentation changes

* Updated the custom environment tutorial for v1.0.0 by @kir0ul ([https://github.com/Farama-Foundation/Gymnasium/pull/709](https://github.com/Farama-Foundation/Gymnasium/pull/709))
* Add swig to installation instructions for Box2D by @btjanaka ([https://github.com/Farama-Foundation/Gymnasium/pull/683](https://github.com/Farama-Foundation/Gymnasium/pull/683))
* Add tutorial Load custom quadruped robot environments using `Gymnasium/MuJoCo/Ant-v5` framework by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/838](https://github.com/Farama-Foundation/Gymnasium/pull/838))
* Add third-party tutorial page to list tutorials write and hosted on other websites by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/867](https://github.com/Farama-Foundation/Gymnasium/pull/867))
* Add more introductory pages by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/791](https://github.com/Farama-Foundation/Gymnasium/pull/791))
* Add figures for each MuJoCo environments representing their action space by @Kallinteris-Andreas ([https://github.com/Farama-Foundation/Gymnasium/pull/762](https://github.com/Farama-Foundation/Gymnasium/pull/762))
* Fix the documentation on blackjack’s starting state by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/893](https://github.com/Farama-Foundation/Gymnasium/pull/893))
* Fix the documentation on Frozenlake and Cliffwalking’s position by @PierreCounathe ([https://github.com/Farama-Foundation/Gymnasium/pull/695](https://github.com/Farama-Foundation/Gymnasium/pull/695))
* Update the classic control environment’s `__init__` and `reset` arguments by @pseudo-rnd-thoughts ([https://github.com/Farama-Foundation/Gymnasium/pull/898](https://github.com/Farama-Foundation/Gymnasium/pull/898))

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.0…v1.0.0a1](https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.0...v1.0.0a1)

## v0.29.1

*Released on 2023-08-21 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.29.1) - [PyPI](https://pypi.org/project/gymnasium/0.29.1/)*

A minimal release that fixes a warning produced by `Wrapper.__getattr__`.
In particular, this function will be removed in v1.0.0 however the reported solution for this was incorrect and the updated solution still caused the warning to show (due to technical python reasons).

### Changes

* The `Wrapper.__getattr__` warning reports the incorrect new function, `get_attr` rather than `get_wrapper_attr`
* When using `get_wrapper_attr`, the `__getattr__` warning is still be raised due to `get_wrapper_attr` using `hasattr` which under the hood uses `__getattr__.` Therefore, updated to remove the unintended warning.
* Add warning to `VectorEnvWrapper.__getattr__` to specify that it also is deprecated in v1.0.0

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.0…v0.29.1](https://github.com/Farama-Foundation/Gymnasium/compare/v0.29.0...v0.29.1)

## v0.29.0

*Released on 2023-07-14 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.29.0) - [PyPI](https://pypi.org/project/gymnasium/0.29.0/)*

### v0.29.0 Release notes

We finally have a software citation for Gymnasium with the plan to release an associated paper after v1.0, thank you to all the contributors over the last 3 years who have made helped Gym and Gymnasium ([https://github.com/Farama-Foundation/Gymnasium/pull/590](https://github.com/Farama-Foundation/Gymnasium/pull/590))

```default
@misc{towers_gymnasium_2023,
        title = {Gymnasium},
        url = {https://zenodo.org/record/8127025},
        abstract = {An API standard for single-agent reinforcement learning environments, with popular reference environments and related utilities (formerly Gym)},
        urldate = {2023-07-08},
        publisher = {Zenodo},
        author = {Towers, Mark and Terry, Jordan K. and Kwiatkowski, Ariel and Balis, John U. and Cola, Gianluca de and Deleu, Tristan and Goulão, Manuel and Kallinteris, Andreas and KG, Arjun and Krimmel, Markus and Perez-Vicente, Rodrigo and Pierré, Andrea and Schulhoff, Sander and Tai, Jun Jet and Shen, Andrew Tan Jin and Younis, Omar G.},
        month = mar,
        year = {2023},
        doi = {10.5281/zenodo.8127026},
}
```

Gymnasium has a [conda package](https://github.com/conda-forge/gymnasium-feedstock), `conda install gymnasium`. Thanks to @ChristofKaufmann for completing this

#### Breaking Changes

* Drop support for Python 3.7 which has reached its end of life support by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/573](https://github.com/Farama-Foundation/Gymnasium/pull/573)
* Update MuJoCo Hopper & Walker2D models to work with MuJoCo >= 2.3.3 by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/589](https://github.com/Farama-Foundation/Gymnasium/pull/589)
* Add deprecation warnings to several features which will be removed in v1.0: `Wrapper.__get_attr__`, `gymnasium.make(..., autoreset=True)`, `gymnasium.make(..., apply_api_compatibility=True)`, `Env.reward_range` and `gymnasium.vector.make`. For their proposed replacement, see [https://github.com/Farama-Foundation/Gymnasium/pull/535](https://github.com/Farama-Foundation/Gymnasium/pull/535)
* Raise error for `Box` bounds of `low > high`, `low == inf` and `high == -inf` by @jjshoots in [https://github.com/Farama-Foundation/Gymnasium/pull/495](https://github.com/Farama-Foundation/Gymnasium/pull/495)
* Add dtype testing for NumPy Arrays in `data_equivalence()` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/515](https://github.com/Farama-Foundation/Gymnasium/pull/515)
* Remove [Jumpy](https://github.com/farama-Foundation/jumpy) from gymnasium wrappers as it was partially implemented with limited testing and usage by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/548](https://github.com/Farama-Foundation/Gymnasium/pull/548)
* Update project require for `jax>=0.4` by @charraut in [https://github.com/Farama-Foundation/Gymnasium/pull/373](https://github.com/Farama-Foundation/Gymnasium/pull/373)

#### New Features

* Remove the restrictions on pygame version, `pygame>=2.1.3` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/558](https://github.com/Farama-Foundation/Gymnasium/pull/558)
* Adding `start` parameter to `MultiDiscrete` space, similar to the `Discrete(..., start)` parameter by @Rayerdyne in [https://github.com/Farama-Foundation/Gymnasium/pull/557](https://github.com/Farama-Foundation/Gymnasium/pull/557)
* Adds testing to `check_env` that closing a closed environment doesn’t raise an error by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/564](https://github.com/Farama-Foundation/Gymnasium/pull/564)
* On initialisation `wrapper.RecordVideo` throws an error if the environment has an invalid render mode `(None, "human", "ansi")` by @robertoschiavone in [https://github.com/Farama-Foundation/Gymnasium/pull/580](https://github.com/Farama-Foundation/Gymnasium/pull/580)
* Add `MaxAndSkipObservation` wrapper by @LucasAlegre in [https://github.com/Farama-Foundation/Gymnasium/pull/561](https://github.com/Farama-Foundation/Gymnasium/pull/561)
* Add `check_environments_match` function for checking if two environments are identical by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/576](https://github.com/Farama-Foundation/Gymnasium/pull/576)
* Add performance debugging utilities, `utils/performance.py` by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/583](https://github.com/Farama-Foundation/Gymnasium/pull/583)
* Added Jax based cliff walking environment by @balisujohn in [https://github.com/Farama-Foundation/Gymnasium/pull/407](https://github.com/Farama-Foundation/Gymnasium/pull/407)
* MuJoCo
  * Add support for relative paths with `xml_file` arguments by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/536](https://github.com/Farama-Foundation/Gymnasium/pull/536)
  * Add support for environments to specify `info` in `reset` by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/540](https://github.com/Farama-Foundation/Gymnasium/pull/540)
  * Remove requirement of environments defining `metadata["render_fps"]`, the value is determined on `__init__` using `dt`  by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/525](https://github.com/Farama-Foundation/Gymnasium/pull/525)
* Experimental
  * Add deprecated wrapper error in `gymnasium.experimental.wrappers` by @charraut in [https://github.com/Farama-Foundation/Gymnasium/pull/341](https://github.com/Farama-Foundation/Gymnasium/pull/341)
  * Add `fps` argument to `RecordVideoV0` for custom fps value that overrides an environment’s internal `render_fps` value by @younik in [https://github.com/Farama-Foundation/Gymnasium/pull/503](https://github.com/Farama-Foundation/Gymnasium/pull/503)
  * Add experimental vector wrappers for lambda observation, action and reward wrappers by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/444](https://github.com/Farama-Foundation/Gymnasium/pull/444)

#### Bug Fixes

* Fix `spaces.Dict.keys()` as `key in keys` was False by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/608](https://github.com/Farama-Foundation/Gymnasium/pull/608)
* Updates the action space of `wrappers.RescaleAction` based on the bounds by @mmcaulif in [https://github.com/Farama-Foundation/Gymnasium/pull/569](https://github.com/Farama-Foundation/Gymnasium/pull/569)
* Remove warnings in the passive environment checker for infinite Box bounds by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/435](https://github.com/Farama-Foundation/Gymnasium/pull/435)
* Revert Lunar Lander Observation space change by @alexdlukens in [https://github.com/Farama-Foundation/Gymnasium/pull/512](https://github.com/Farama-Foundation/Gymnasium/pull/512)
* Fix URL links in `check_env` by @robertoschiavone in [https://github.com/Farama-Foundation/Gymnasium/pull/554](https://github.com/Farama-Foundation/Gymnasium/pull/554)
* Update `shimmy[gym]` to `shimmy[gym-v21]` or `shimmy[gym-v26]` by @elliottower in [https://github.com/Farama-Foundation/Gymnasium/pull/433](https://github.com/Farama-Foundation/Gymnasium/pull/433)
* Fix several issues within the experimental vector environment and wrappers by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/516](https://github.com/Farama-Foundation/Gymnasium/pull/516)
* Video recorder wrapper
  * Fix `VideoRecorder` on `reset` to empty `recorded_frames` rather than `frames` by @voidflight in [https://github.com/Farama-Foundation/Gymnasium/pull/518](https://github.com/Farama-Foundation/Gymnasium/pull/518)
  * Remove `Env.close` in `VideoRecorder.close` by @qgallouedec in [https://github.com/Farama-Foundation/Gymnasium/pull/533](https://github.com/Farama-Foundation/Gymnasium/pull/533)
  * Fix `VideoRecorder` and `RecordVideoV0` to move `import moviepy` such that `__del__` doesn’t raise `AttributeErrors` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/553](https://github.com/Farama-Foundation/Gymnasium/pull/553)
* Mujoco
  * Remove Hopper-v4’s old render API func by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/588](https://github.com/Farama-Foundation/Gymnasium/pull/588)
  * Fix TypeError when closing rendering by @sonelu in ([https://github.com/Farama-Foundation/Gymnasium/pull/440](https://github.com/Farama-Foundation/Gymnasium/pull/440))
  * Fix the wrong `nstep` in `_step_mujoco_simulation` function of `MujocoEnv` by @xuanhien070594 in [https://github.com/Farama-Foundation/Gymnasium/pull/424](https://github.com/Farama-Foundation/Gymnasium/pull/424)
  * Allow a different number of actuator control from the action space by @reginald-mclean in [https://github.com/Farama-Foundation/Gymnasium/pull/604](https://github.com/Farama-Foundation/Gymnasium/pull/604)

#### Documentation Updates

* Allow users to view source code of referenced objects on the website by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/497](https://github.com/Farama-Foundation/Gymnasium/pull/497)
* Update website homepage by @elliottower in [https://github.com/Farama-Foundation/Gymnasium/pull/482](https://github.com/Farama-Foundation/Gymnasium/pull/482)
* Make atari documentation consistent by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/418](https://github.com/Farama-Foundation/Gymnasium/pull/418) and add missing descriptions by @dylwil3 in [https://github.com/Farama-Foundation/Gymnasium/pull/510](https://github.com/Farama-Foundation/Gymnasium/pull/510)
* Add third party envs: safety gymnasium, pyflyt, Gym-Trading-Env, stable-retro, DACBench, gym-cellular-automata by @elliottower, @stefanbschneider, @ClementPerroud, @jjshoots, @MatPoliquin, and @robertoschiavone in #450, #451, #474, #487, #529, #538, #581
* Update MuJoCo documentation for all environments and base mujoco environment by @Kallinteris-Andreas in #524, #522
* Update CartPole reward documentation to clarify different maximum rewards for v0 and v1 by @robertoschiavone in [https://github.com/Farama-Foundation/Gymnasium/pull/429](https://github.com/Farama-Foundation/Gymnasium/pull/429)
* Clarify Frozen lake time limit for `FrozenLake4x4` and `FrozenLake8x8` environments by @yaniv-peretz in [https://github.com/Farama-Foundation/Gymnasium/pull/459](https://github.com/Farama-Foundation/Gymnasium/pull/459)
* Typo in the documentation for single_observation_space by @kvrban in [https://github.com/Farama-Foundation/Gymnasium/pull/491](https://github.com/Farama-Foundation/Gymnasium/pull/491)
* Fix the rendering of warnings on the website by @helpingstar in [https://github.com/Farama-Foundation/Gymnasium/pull/520](https://github.com/Farama-Foundation/Gymnasium/pull/520)

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.28.1…v0.29.0](https://github.com/Farama-Foundation/Gymnasium/compare/v0.28.1...v0.29.0)

## v0.28.1

*Released on 2023-03-25 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.28.1) - [PyPI](https://pypi.org/project/gymnasium/0.28.1/)*

### v0.28.1 Release notes

Small emergency release to fix several issues

* Fixed `gymnasium.vector` as the `gymnasium/__init__.py` as it isn’t imported [https://github.com/Farama-Foundation/Gymnasium/pull/403](https://github.com/Farama-Foundation/Gymnasium/pull/403)
* Update third party envs to separate environments that support gymnasium and gym and have a consistent style [https://github.com/Farama-Foundation/Gymnasium/pull/404](https://github.com/Farama-Foundation/Gymnasium/pull/404)
* Update the documentation for v0.28 as frontpage gif had the wrong link, experimental documentation was missing and add gym release notes [https://github.com/Farama-Foundation/Gymnasium/pull/405](https://github.com/Farama-Foundation/Gymnasium/pull/405)

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.28.0…v0.28.1](https://github.com/Farama-Foundation/Gymnasium/compare/v0.28.0...v0.28.1)

## v0.28.0

*Released on 2023-03-24 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.28.0) - [PyPI](https://pypi.org/project/gymnasium/0.28.0/)*

### v0.28.0 Release notes

This release introduces improved support for the reproducibility of Gymnasium environments, particularly for offline reinforcement learning. `gym.make` can now create the entire environment stack, including wrappers, such that training libraries or offline datasets can specify all of the arguments and wrappers used for an environment. For a majority of standard usage (`gym.make(”EnvironmentName-v0”)`), this will be backwards compatible except  for certain fairly uncommon cases (i.e. `env.spec` and `env.unwrapped.spec` return different specs) this is a breaking change. See the reproducibility details section for more info.
In v0.27, we added the `experimental` folder to allow us to develop several new features (wrappers and hardware accelerated environments). We’ve introduced a new experimental `VectorEnv` class. This class does not inherit from the standard `Env` class, and will allow for dramatically more efficient parallelization features. We plan to improve the implementation and add vector based wrappers in several minor releases over the next few months.
Additionally, we have optimized module loading so that PyTorch or Jax are only loaded when users import wrappers that require them, not on `import gymnasium`.

#### Reproducibility details

In previous versions, Gymnasium supported `gym.make(spec)` where the `spec` is an `EnvSpec` from `gym.spec(str)` or `env.spec` and worked identically to the string based `gym.make(“”)`. In both cases, there was no way to specify additional wrappers that should be applied to an environment. With this release, we added `additional_wrappers` to `EnvSpec` for specifying wrappers applied to the base environment (`TimeLimit`, `PassiveEnvChecker`, `Autoreset` and `ApiCompatibility` are not included as they are specify in other fields).
This additional field will allow users to accurately save or reproduce an environment used in training for a policy or to generate an offline RL dataset. We provide a json converter function (`EnvSpec.to_json`) for saving the `EnvSpec` to a “safe” file type however there are several cases (NumPy data, functions) which cannot be saved to json. In these cases, we recommend pickle but be warned that this can allow remote users to include malicious data in the spec.

```default
import gymnasium as gym

env = gym.make("CartPole-v0")
env = gym.wrappers.TimeAwareObservation(env)
print(env)  
# <TimeAwareObservation<TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v0>>>>>>
env_spec = env.spec
env_spec.pprint()
# id=CartPole-v0
# reward_threshold=195.0
# max_episode_steps=200
# additional_wrappers=[
# 	name=TimeAwareObservation, kwargs={}
# ]

import json
import pickle

json_env_spec = json.loads(env_spec.to_json())
pickled_env_spec = pickle.loads(pickle.dumps(env_spec))
recreated_env = gym.make(json_env_spec)
print(recreated_env)  
# <TimeAwareObservation<TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v0>>>>>>
# Be aware that the `TimeAwareObservation` was included by `make`
```

To support this type of recreation, wrappers must inherit from `gym.utils.RecordConstructorUtils` to allow `gym.make` to know what arguments to create the wrapper with. Gymnasium has implemented this for all built-in wrappers but for external projects, should be added to each wrapper. To do this, call `gym.utils.RecordConstructorUtils.__init__(self, …)` in the first line of the wrapper’s constructor with identical l keyword arguments as passed to the wrapper’s constructor, except for `env`. As an example see the [Atari Preprocessing wrapper](https://github.com/Farama-Foundation/Gymnasium/blob/8c167b868dd386ac1eb4bbe2fb25da3da174c75d/gymnasium/experimental/wrappers/atari_preprocessing.py#L65)
For a more detailed discussion, see the original PRs - [https://github.com/Farama-Foundation/Gymnasium/pull/292](https://github.com/Farama-Foundation/Gymnasium/pull/292) and [https://github.com/Farama-Foundation/Gymnasium/pull/355](https://github.com/Farama-Foundation/Gymnasium/pull/355)

#### Other Major Changes

* In Gymnasium v0.26, the `GymV22Compatibility` environment was added to support Gym-based environments in Gymnasium. However, the name was incorrect as the env supported Gym’s v0.21 API, not v0.22, therefore, we have updated it to `GymV21Compatibility` to accurately reflect the API supported. [https://github.com/Farama-Foundation/Gymnasium/pull/282](https://github.com/Farama-Foundation/Gymnasium/pull/282)
* The `Sequence` space allows for a dynamic number of elements in an observation or action space sample. To make this more efficient, we added a  `stack` argument which can support which can support a more efficient representation of an element than a `tuple`, which was what was previously supported. [https://github.com/Farama-Foundation/Gymnasium/pull/284](https://github.com/Farama-Foundation/Gymnasium/pull/284)
* `Box.sample` previously would clip incorrectly for up-bounded spaces such that 0 could never be sampled if the dtype was discrete or boolean. This is fixed such that 0 can be sampled in these cases. [https://github.com/Farama-Foundation/Gymnasium/pull/249](https://github.com/Farama-Foundation/Gymnasium/pull/249)
* If `jax` or `pytorch` was installed then on `import gymnasium` both of these modules would also be loaded causing significant slow downs in load time. This is now fixed such that `jax` and `torch` are only loaded when particular wrappers is loaded by the user. [https://github.com/Farama-Foundation/Gymnasium/pull/323](https://github.com/Farama-Foundation/Gymnasium/pull/323)
* In v0.26, we added parameters for `Wrapper` to allow different observation and action types to be specified for the wrapper and its sub-environment. However, this raised type issues with pyright and mypy, this is now fixed through Wrapper having four generic arguments, `[ObsType, ActType, WrappedEnvObsType, WrappedEnvActType]`. [https://github.com/Farama-Foundation/Gymnasium/pull/337](https://github.com/Farama-Foundation/Gymnasium/pull/337)
* In v0.25 and 0.v26 several new space types were introduced, `Text`, `Graph` and `Sequence` however the vector utility functions were not updated to support these spaces. Support for these spaces has been added to the experimental vector space utility functions: `batch_space`, `concatenate`, `iterate` and `create_empty_array`. [https://github.com/Farama-Foundation/Gymnasium/pull/223](https://github.com/Farama-Foundation/Gymnasium/pull/223)
* Due to a lack of testing the experimental stateful observation wrappers (`FrameStackObservation`, `DelayObservation` and `TimeAwareObservation`) did not work as expected. These wrappers are now fixed and testing has been added. [https://github.com/Farama-Foundation/Gymnasium/pull/224](https://github.com/Farama-Foundation/Gymnasium/pull/224)

#### Minor changes

* Allow the statistics of NormalizeX wrappers to be disabled and enabled for use during evaluation by @raphajaner in [https://github.com/Farama-Foundation/Gymnasium/pull/268](https://github.com/Farama-Foundation/Gymnasium/pull/268)
* Fix AttributeError in lunar_lander.py by @DrRyanHuang in [https://github.com/Farama-Foundation/Gymnasium/pull/278](https://github.com/Farama-Foundation/Gymnasium/pull/278)
* Add testing for docstrings (doctest) such that docstrings match implementations by @valentin-cnt in [https://github.com/Farama-Foundation/Gymnasium/pull/281](https://github.com/Farama-Foundation/Gymnasium/pull/281)
* Type hint fixes and added `__all__` dunder by @howardh in [https://github.com/Farama-Foundation/Gymnasium/pull/321](https://github.com/Farama-Foundation/Gymnasium/pull/321)
* Fix type hints errors in gymnasium/spaces by @valentin-cnt in [https://github.com/Farama-Foundation/Gymnasium/pull/327](https://github.com/Farama-Foundation/Gymnasium/pull/327)
* Update the experimental vector shared memory util functions by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/339](https://github.com/Farama-Foundation/Gymnasium/pull/339)
* Change Gymnasium Notices to Farama Notifications by @jjshoots in [https://github.com/Farama-Foundation/Gymnasium/pull/332](https://github.com/Farama-Foundation/Gymnasium/pull/332)
* Added Jax-based Blackjack environment by @balisujohn in [https://github.com/Farama-Foundation/Gymnasium/pull/338](https://github.com/Farama-Foundation/Gymnasium/pull/338)

#### Documentation changes

* Fix references of the MultiBinary and MultiDiscrete classes in documentation by @Matyasch in [https://github.com/Farama-Foundation/Gymnasium/pull/279](https://github.com/Farama-Foundation/Gymnasium/pull/279)
* Add Comet integration by @nerdyespresso in [https://github.com/Farama-Foundation/Gymnasium/pull/304](https://github.com/Farama-Foundation/Gymnasium/pull/304)
* Update atari documentation by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/330](https://github.com/Farama-Foundation/Gymnasium/pull/330)
* Document Box integer bounds by @mihaic in [https://github.com/Farama-Foundation/Gymnasium/pull/331](https://github.com/Farama-Foundation/Gymnasium/pull/331)
* Add docstring parser to remove duplicate in Gymnasium website by @valentin-cnt in [https://github.com/Farama-Foundation/Gymnasium/pull/329](https://github.com/Farama-Foundation/Gymnasium/pull/329)
* Fix a grammatical mistake in basic usage page by @keyb0ardninja in [https://github.com/Farama-Foundation/Gymnasium/pull/333](https://github.com/Farama-Foundation/Gymnasium/pull/333)
* Update docs/README.md to link to a new CONTRIBUTING.md for docs by @mgoulao in [https://github.com/Farama-Foundation/Gymnasium/pull/340](https://github.com/Farama-Foundation/Gymnasium/pull/340)
* `MuJoCo/Ant` clarify the lack of `use_contact_forces` on  v3 (and older) by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/342](https://github.com/Farama-Foundation/Gymnasium/pull/342)

#### What’s Changed

Thank you to our new contributors in this release: @Matyasch, @DrRyanHuang, @nerdyespresso, @khoda81, @howardh, @mihaic, and @keyb0ardninja.

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.27.1…v0.28.0](https://github.com/Farama-Foundation/Gymnasium/compare/v0.27.1...v0.28.0)

## v0.27.1

*Released on 2023-01-20 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.27.1) - [PyPI](https://pypi.org/project/gymnasium/0.27.1/)*

### Release Notes

#### Bugs fixed

* Replace `np.bool8` with `np.bool_` for numpy 1.24 deprecation warning by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/221](https://github.com/Farama-Foundation/Gymnasium/pull/221)
* Remove shimmy as a core dependency by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/272](https://github.com/Farama-Foundation/Gymnasium/pull/272)
* Fix silent bug in ResizeObservation for 2-dimensional observations. by @ianyfan in [https://github.com/Farama-Foundation/Gymnasium/pull/230](https://github.com/Farama-Foundation/Gymnasium/pull/230) and by @RedTachyon in [https://github.com/Farama-Foundation/Gymnasium/pull/254](https://github.com/Farama-Foundation/Gymnasium/pull/254)
* Change env checker assertation to warning by @jjshoots in [https://github.com/Farama-Foundation/Gymnasium/pull/215](https://github.com/Farama-Foundation/Gymnasium/pull/215)
* Revert `make` error when render mode is used without metadata render modes by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/216](https://github.com/Farama-Foundation/Gymnasium/pull/216)
* Update prompt messages for extra dependencies by @XuehaiPan in [https://github.com/Farama-Foundation/Gymnasium/pull/250](https://github.com/Farama-Foundation/Gymnasium/pull/250)
* Fix return type of `AsyncVectorEnv.reset` by @younik in [https://github.com/Farama-Foundation/Gymnasium/pull/252](https://github.com/Farama-Foundation/Gymnasium/pull/252)
* Update the jumpy error to specify the pip install is jax-jumpy by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/255](https://github.com/Farama-Foundation/Gymnasium/pull/255)
* Fix type annotations of `callable` to `Callable` by @ianyfan in [https://github.com/Farama-Foundation/Gymnasium/pull/259](https://github.com/Farama-Foundation/Gymnasium/pull/259)
* Fix experimental normalize reward wrapper by @rafaelcp in [https://github.com/Farama-Foundation/Gymnasium/pull/277](https://github.com/Farama-Foundation/Gymnasium/pull/277)

#### New features/improvements

* Improve LunarLander-v2 `step` performance by >1.5x by @PaulMest in [https://github.com/Farama-Foundation/Gymnasium/pull/235](https://github.com/Farama-Foundation/Gymnasium/pull/235)
* Added vector env support to StepAPICompatibility wrapper by @nidhishs in [https://github.com/Farama-Foundation/Gymnasium/pull/238](https://github.com/Farama-Foundation/Gymnasium/pull/238)
* Allow sequence to accept stacked np arrays if the feature space is Box by @jjshoots in [https://github.com/Farama-Foundation/Gymnasium/pull/241](https://github.com/Farama-Foundation/Gymnasium/pull/241)
* Improve the warning when an error is raised from a plugin by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/225](https://github.com/Farama-Foundation/Gymnasium/pull/225)
* Add changelog (release notes) to the website by @mgoulao in [https://github.com/Farama-Foundation/Gymnasium/pull/257](https://github.com/Farama-Foundation/Gymnasium/pull/257)
* Implement RecordVideoV0 by @younik in [https://github.com/Farama-Foundation/Gymnasium/pull/246](https://github.com/Farama-Foundation/Gymnasium/pull/246)
* Add explicit error messages when unflatten discrete and multidiscrete fail by @PierreMardon in [https://github.com/Farama-Foundation/Gymnasium/pull/267](https://github.com/Farama-Foundation/Gymnasium/pull/267)

#### Documentation updates

* Added doctest to CI and fixed all existing errors in docstrings by @valentin-cnt in [https://github.com/Farama-Foundation/Gymnasium/pull/274](https://github.com/Farama-Foundation/Gymnasium/pull/274)
* Add a tutorial for vectorized envs using A2C.  by @till2 in [https://github.com/Farama-Foundation/Gymnasium/pull/234](https://github.com/Farama-Foundation/Gymnasium/pull/234)
* Fix `MuJoCo.Humanoid` action description by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/206](https://github.com/Farama-Foundation/Gymnasium/pull/206)
* `Ant` `use_contact_forces` obs and reward DOC by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/218](https://github.com/Farama-Foundation/Gymnasium/pull/218)
* `MuJoCo.Reacher-v4` doc fixes by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/219](https://github.com/Farama-Foundation/Gymnasium/pull/219)
* Mention truncation in the migration guide by @RedTachyon in [https://github.com/Farama-Foundation/Gymnasium/pull/105](https://github.com/Farama-Foundation/Gymnasium/pull/105)
* docs(tutorials): fixed environment creation link by @lpizzinidev in [https://github.com/Farama-Foundation/Gymnasium/pull/244](https://github.com/Farama-Foundation/Gymnasium/pull/244)
* `Mujoco/Hooper` doc minor typo fix by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/247](https://github.com/Farama-Foundation/Gymnasium/pull/247)
* Add comment describing what convolve does in A2C tutorial by @metric-space in [https://github.com/Farama-Foundation/Gymnasium/pull/264](https://github.com/Farama-Foundation/Gymnasium/pull/264)
* Fix environment versioning in README.md by @younik in [https://github.com/Farama-Foundation/Gymnasium/pull/270](https://github.com/Farama-Foundation/Gymnasium/pull/270)
* Add Tutorials galleries by @mgoulao in [https://github.com/Farama-Foundation/Gymnasium/pull/258](https://github.com/Farama-Foundation/Gymnasium/pull/258)

#### Thanks to the new contributors to Gymnasium, if you want to get involved, join our discord server. Linked in the readme.

* @PaulMest made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/235](https://github.com/Farama-Foundation/Gymnasium/pull/235)
* @nidhishs made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/238](https://github.com/Farama-Foundation/Gymnasium/pull/238)
* @lpizzinidev made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/244](https://github.com/Farama-Foundation/Gymnasium/pull/244)
* @ianyfan made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/230](https://github.com/Farama-Foundation/Gymnasium/pull/230)
* @metric-space made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/264](https://github.com/Farama-Foundation/Gymnasium/pull/264)
* @PierreMardon made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/267](https://github.com/Farama-Foundation/Gymnasium/pull/267)
* @valentin-cnt made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/274](https://github.com/Farama-Foundation/Gymnasium/pull/274)
* @rafaelcp made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/277](https://github.com/Farama-Foundation/Gymnasium/pull/277)

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.27.0…v0.27.1](https://github.com/Farama-Foundation/Gymnasium/compare/v0.27.0...v0.27.1)

## v0.27.0

*Released on 2022-12-12 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.27.0) - [PyPI](https://pypi.org/project/gymnasium/0.27.0/)*

### Release Notes

Gymnasium 0.27.0 is our first major release of Gymnasium. It has several significant new features, and numerous small bug fixes and code quality improvements as we work through our backlog. There should be no breaking changes beyond dropping Python 3.6 support and remove the mujoco `Viewer` class in favor of a `MujocoRendering` class. You should be able to upgrade your code that’s using Gymnasium 0.26.x to 0.27.0 with little-to-no-effort.

Like always, our development roadmap is publicly available [here](https://github.com/Farama-Foundation/Gymnasium/issues/12) so you can follow our future plans. The only large breaking changes that are still planned are switching selected environments to use hardware accelerated physics engines and our long standing plans for overhauling the vector API and built-in wrappers.

This release notably includes an entirely new part of the library: `gymnasium.experimental`. We are adding new features, wrappers and functional environment API discussed below for users to test and try out to find bugs and provide feedback.

#### New Wrappers

These new wrappers, accessible in `gymnasium.experimental.wrappers`, see the full list in [https://gymnasium.farama.org/main/api/experimental/](https://gymnasium.farama.org/main/api/experimental/) are aimed to replace the wrappers in gymnasium v0.30.0 and contain several improvements

* (Work in progress) Support arbitrarily complex observation / action spaces. As RL has advanced, action and observation spaces are becoming more complex and the current wrappers were not implemented with this mind.
* Support for Jax-based environments. With hardware accelerated environments, i.e. Brax, written in Jax and similar PyTorch based programs, NumPy is not the only game in town anymore for writing environments. Therefore, these upgrades will use [Jumpy](https://github.com/farama-Foundation/jumpy), a project developed by Farama Foundation to provide automatic compatibility for NumPy, Jax and in the future PyTorch data for a large subset of the NumPy functions.
* More wrappers. Projects like [Supersuit](https://github.com/farama-Foundation/supersuit) aimed to bring more wrappers for RL, however, many users were not aware of the wrappers, so we plan to move the wrappers into Gymnasium. If we are missing common wrappers from the list provided above, please create an issue and we would be interested in adding it.
* Versioning. Like environments, the implementation details of wrappers can cause changes in agent performance. Therefore, we propose adding version numbers to all wrappers, i.e., `LambaActionV0`. We don’t expect these version numbers to change regularly and will act similarly to environment version numbers. This should ensure that all users know when significant changes could affect your agent’s performance for environments and wrappers. Additionally, we hope that this will improve reproducibility of RL in the future, which is critical for academia.
* In v28, we aim to rewrite the VectorEnv to not inherit from Env, as a result new vectorized versions of the wrappers will be provided.

Core developers: @gianlucadecola, @RedTachyon, @pseudo-rnd-thoughts

#### Functional API

The `Env` class provides a very generic structure for environments to be written in allowing high flexibility in the program structure. However, this limits the ability to efficiently vectorize environments, compartmentalize the environment code, etc. Therefore, the `gymnasium.experimental.FuncEnv` provides a much more strict structure for environment implementation with stateless functions, for every stage of the environment implementation. This class does not inherit from `Env` and requires a translation / compatibility class for doing this. We already provide a `FuncJaxEnv` for converting jax-based `FuncEnv` to `Env`. We hope this will help improve the readability of environment implementations along with potential speed-ups for users that vectorize their code.

This API is very experimental so open to changes in the future. We are interested in feedback from users who try to use the API which we believe will be in particular interest to users exploring RL planning, model-based RL and modifying environment functions like the rewards.

Core developers: @RedTachyon, @pseudo-rnd-thoughts, @balisujohn

#### Other Major changes

* Refactor Mujoco Rendering mechanisms to use a separate thread for OpenGL. Remove `Viewer` in favor of `MujocoRenderer` which offscreen, human and other render mode can use by @rodrigodelazcano in [https://github.com/Farama-Foundation/Gymnasium/pull/112](https://github.com/Farama-Foundation/Gymnasium/pull/112)
* Add deprecation warning to `gym.make(..., apply_env_compatibility=True)` in favour of `gym.make("GymV22Environment", env_id="...")` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/125](https://github.com/Farama-Foundation/Gymnasium/pull/125)
* Add `gymnasium.pprint_registry()` for pretty printing the gymnasium registry by @kad99kev in [https://github.com/Farama-Foundation/Gymnasium/pull/124](https://github.com/Farama-Foundation/Gymnasium/pull/124)
* Changes `Discrete.dtype` to `np.int64` such that samples are `np.int64` not python ints. by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/141](https://github.com/Farama-Foundation/Gymnasium/pull/141)
* Add migration guide for OpenAI Gym v21 to v26 by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/72](https://github.com/Farama-Foundation/Gymnasium/pull/72)
* Add complete type hinting of `core.py` for `Env`, `Wrapper` and more by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/39](https://github.com/Farama-Foundation/Gymnasium/pull/39)
* Add complete type hinting for all spaces in `gymnasium.spaces` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/37](https://github.com/Farama-Foundation/Gymnasium/pull/37)
* Make window in `play()` resizable by @Markus28 in [https://github.com/Farama-Foundation/Gymnasium/pull/190](https://github.com/Farama-Foundation/Gymnasium/pull/190)
* Add REINFORCE implementation tutorial by @siddarth-c in [https://github.com/Farama-Foundation/Gymnasium/pull/155](https://github.com/Farama-Foundation/Gymnasium/pull/155)

#### Bug fixes and documentation changes

* Remove auto close in `VideoRecorder` wrapper by @younik in [https://github.com/Farama-Foundation/Gymnasium/pull/42](https://github.com/Farama-Foundation/Gymnasium/pull/42)
* Change `seeding.np_random` error message to report seed type by @theo-brown in [https://github.com/Farama-Foundation/Gymnasium/pull/74](https://github.com/Farama-Foundation/Gymnasium/pull/74)
* Include shape in MujocoEnv error message by @ikamensh in [https://github.com/Farama-Foundation/Gymnasium/pull/83](https://github.com/Farama-Foundation/Gymnasium/pull/83)
* Add pretty Feature/GitHub issue form by @tobirohrer in [https://github.com/Farama-Foundation/Gymnasium/pull/89](https://github.com/Farama-Foundation/Gymnasium/pull/89)
* Added testing for the render return data in `check_env` and `PassiveEnvChecker` by @Markus28 in [https://github.com/Farama-Foundation/Gymnasium/pull/117](https://github.com/Farama-Foundation/Gymnasium/pull/117)
* Fix docstring and update action space description for classic control environments by @Thytu in [https://github.com/Farama-Foundation/Gymnasium/pull/123](https://github.com/Farama-Foundation/Gymnasium/pull/123)
* Fix `__all__` in root `__init__.py` to specify the correct folders by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/130](https://github.com/Farama-Foundation/Gymnasium/pull/130)
* Fix `play()` assertion error by @Markus28 in [https://github.com/Farama-Foundation/Gymnasium/pull/132](https://github.com/Farama-Foundation/Gymnasium/pull/132)
* Update documentation for Frozen Lake `is_slippy` by @MarionJS in [https://github.com/Farama-Foundation/Gymnasium/pull/136](https://github.com/Farama-Foundation/Gymnasium/pull/136)
* Fixed warnings when `render_mode` is None by @younik in [https://github.com/Farama-Foundation/Gymnasium/pull/143](https://github.com/Farama-Foundation/Gymnasium/pull/143)
* Added `is_np_flattenable` property to documentation by @Markus28 in [https://github.com/Farama-Foundation/Gymnasium/pull/172](https://github.com/Farama-Foundation/Gymnasium/pull/172)
* Updated Wrapper documentation by @Markus28 in [https://github.com/Farama-Foundation/Gymnasium/pull/173](https://github.com/Farama-Foundation/Gymnasium/pull/173)
* Updated formatting of spaces documentation by @Markus28 in [https://github.com/Farama-Foundation/Gymnasium/pull/174](https://github.com/Farama-Foundation/Gymnasium/pull/174)
* For FrozenLake, add seeding in random map generation by @kir0ul in [https://github.com/Farama-Foundation/Gymnasium/pull/139](https://github.com/Farama-Foundation/Gymnasium/pull/139)
* Add notes for issues when unflattening samples from flattened spaces by @rusu24edward in [https://github.com/Farama-Foundation/Gymnasium/pull/164](https://github.com/Farama-Foundation/Gymnasium/pull/164)
* Include pusher environment page to website by @axb2035 in [https://github.com/Farama-Foundation/Gymnasium/pull/171](https://github.com/Farama-Foundation/Gymnasium/pull/171)
* Add check in `AsyncVectorEnv` for success before splitting result in `step_wait` by @aaronwalsman in [https://github.com/Farama-Foundation/Gymnasium/pull/178](https://github.com/Farama-Foundation/Gymnasium/pull/178)
* Add documentation for `MuJoCo.Ant-v4.use_contact_forces` by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/183](https://github.com/Farama-Foundation/Gymnasium/pull/183)
* Fix typos in README.md by @cool-RR in [https://github.com/Farama-Foundation/Gymnasium/pull/184](https://github.com/Farama-Foundation/Gymnasium/pull/184)
* Add documentation for `MuJoCo.Ant` v4 changelog by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/186](https://github.com/Farama-Foundation/Gymnasium/pull/186)
* Fix `MuJoCo.Ant` action order in documentation by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/208](https://github.com/Farama-Foundation/Gymnasium/pull/208)
* Add `raise-from` exception for the whole codebase by @cool-RR in [https://github.com/Farama-Foundation/Gymnasium/pull/205](https://github.com/Farama-Foundation/Gymnasium/pull/205)

#### Behind-the-scenes changes

* Docs Versioning by @mgoulao in [https://github.com/Farama-Foundation/Gymnasium/pull/73](https://github.com/Farama-Foundation/Gymnasium/pull/73)
* Added Atari environments to tests, removed dead code by @Markus28 in [https://github.com/Farama-Foundation/Gymnasium/pull/78](https://github.com/Farama-Foundation/Gymnasium/pull/78)
* Fix missing build steps in versioning workflows by @mgoulao in [https://github.com/Farama-Foundation/Gymnasium/pull/81](https://github.com/Farama-Foundation/Gymnasium/pull/81)
* Small improvements to environments pages by @mgoulao in [https://github.com/Farama-Foundation/Gymnasium/pull/110](https://github.com/Farama-Foundation/Gymnasium/pull/110)
* Update the third-party environment documentation by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/138](https://github.com/Farama-Foundation/Gymnasium/pull/138)
* Update docstrings for improved documentation by @axb2035 in [https://github.com/Farama-Foundation/Gymnasium/pull/160](https://github.com/Farama-Foundation/Gymnasium/pull/160)
* Test core dependencies in CI by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Gymnasium/pull/146](https://github.com/Farama-Foundation/Gymnasium/pull/146)
* Update and rerun `pre-commit` hooks for better code quality by @XuehaiPan in [https://github.com/Farama-Foundation/Gymnasium/pull/179](https://github.com/Farama-Foundation/Gymnasium/pull/179)

## v0.26.3

*Released on 2022-10-24 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.26.3) - [PyPI](https://pypi.org/project/gymnasium/0.26.3/)*

### Release Notes

Note: ale-py (atari) has not updated to Gymnasium yet. Therefore `pip install gymnasium[atari]` will fail, this will be fixed in `v0.27`. In the meantime, use `pip install shimmy[atari]` for the fix.

#### Bug Fixes

* Added Gym-Gymnasium compatibility converter to allow users to use Gym environments in Gymnasium by @RedTachyon in [https://github.com/Farama-Foundation/Gymnasium/pull/61](https://github.com/Farama-Foundation/Gymnasium/pull/61)
* Modify metadata in the `HumanRendering` and `RenderCollection` wrappers to have the correct metadata by @RedTachyon in [https://github.com/Farama-Foundation/Gymnasium/pull/35](https://github.com/Farama-Foundation/Gymnasium/pull/35)
* Simplified `EpisodeStatisticsRecorder` wrapper  by @DavidSlayback in [https://github.com/Farama-Foundation/Gymnasium/pull/31](https://github.com/Farama-Foundation/Gymnasium/pull/31)
* Fix integer overflow in MultiDiscrete.flatten() by @olipinski in [https://github.com/Farama-Foundation/Gymnasium/pull/55](https://github.com/Farama-Foundation/Gymnasium/pull/55)
* Re-add the ability to specify the XML file for Mujoco environments by @Kallinteris-Andreas in [https://github.com/Farama-Foundation/Gymnasium/pull/70](https://github.com/Farama-Foundation/Gymnasium/pull/70)

#### Documentation change

* Add a tutorial for training an agent in Blackjack by @till2 in [https://github.com/Farama-Foundation/Gymnasium/pull/64](https://github.com/Farama-Foundation/Gymnasium/pull/64)
* A very long list of documentation updates by @mgoulao, @vairodp, @WillDudley, @pseudo-rnd-thoughts and @jjshoots

**Full Changelog**: [https://github.com/Farama-Foundation/Gymnasium/compare/v0.26.2…v0.26.3](https://github.com/Farama-Foundation/Gymnasium/compare/v0.26.2...v0.26.3)

#### Thank you for the new contributors

* @vairodp made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/41](https://github.com/Farama-Foundation/Gymnasium/pull/41)
* @DavidSlayback made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/31](https://github.com/Farama-Foundation/Gymnasium/pull/31)
* @WillDudley made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/51](https://github.com/Farama-Foundation/Gymnasium/pull/51)
* @olipinski made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/55](https://github.com/Farama-Foundation/Gymnasium/pull/55)
* @jjshoots made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/58](https://github.com/Farama-Foundation/Gymnasium/pull/58)
* @vmoens made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/60](https://github.com/Farama-Foundation/Gymnasium/pull/60)
* @till2 made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/64](https://github.com/Farama-Foundation/Gymnasium/pull/64)
* @Kallinteris-Andreas made their first contribution in [https://github.com/Farama-Foundation/Gymnasium/pull/70](https://github.com/Farama-Foundation/Gymnasium/pull/70)

## v0.26.2

*Released on 2022-10-05 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.26.2) - [PyPI](https://pypi.org/project/gymnasium/0.26.2/)*

This Release is an upstreamed version of [Gym v26.2](https://github.com/openai/gym/releases/tag/0.26.2)

### Bugs Fixes

* As reset now returns (obs, info) then in the vector environments, this caused the final step’s info to be overwritten. Now, the final observation and info are contained within the info as “final_observation” and “final_info” @pseudo-rnd-thoughts
* Adds warnings when trying to render without specifying the render_mode @younik
* Updates Atari Preprocessing such that the wrapper can be pickled @vermouth1992
* Github CI was hardened to such that the CI just has read permissions @sashashura
* Clarify and fix typo in GraphInstance @ekalosak

## v0.26.1

*Released on 2022-09-16 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.26.1) - [PyPI](https://pypi.org/project/gymnasium/0.26.1/)*

This Release is an upstreamed version of [Gym v26.1](https://github.com/openai/gym/releases/tag/0.26.1)

In addition, the [gym docs](https://github.com/farama-Foundation/gym-docs) repo has been merged in with the new website [https://gymnasium.farama.org/](https://gymnasium.farama.org/)

## 0.26.0: Initial Release

*Released on 2022-09-13 - [GitHub](https://github.com/Farama-Foundation/Gymnasium/releases/tag/v0.26.0) - [PyPI](https://pypi.org/project/gymnasium/0.26.0/)*

This is the first release of Gymnasium, a maintained fork of OpenAI Gym

This release is identical to the Gym v0.26.0 except for the project name (Gymnasium) and Code of Conduct

Read [https://github.com/Farama-Foundation/Gymnasium/issues/12](https://github.com/Farama-Foundation/Gymnasium/issues/12) for the roadmap of changes
