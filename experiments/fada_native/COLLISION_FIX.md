# Opt-in T1 collision diagnostic

`ObstacleTransferConfig(box_collision_mode="convex_mesh")` replaces each box collision primitive with its identical eight-corner convex mesh, using MuJoCo's convex collision path. The default is `analytic`; existing configurations do not silently opt in. MJX is not supported by this diagnostic option.

Motivation: on MuJoCo 3.6.0, replay of the pose_v2 checkpoint at update 261 showed negative box-box contact distances even though an independent 15-axis separating-axis test found positive separation. A standalone two-box reproducer preserves the issue. These contacts can affect solver forces as well as collision termination.

The conversion preserves geometry names, dimensions, poses, margins, friction, collision masks, and task collision tolerance. Explicit inertias copied from the primitive model prevent mesh compiler rounding or principal-axis ordering from changing body mass properties. The generated XML hash and scene manifest record the variant.

Run `PYTHONPATH=. JAX_PLATFORMS=cpu .runtime/mac_cpu/venv/bin/python experiments/fada_native/test_convex_box_collision.py` locally. Tests cover the isolated failing pose, positive 3 mm separation, real 3 mm overlap, full-scene world vertices, body inertias and contact parameters. The fixture is embedded, with no dependency on experiment output paths.

This is a simulator correction candidate, not a PPO algorithm change. Existing checkpoints may be re-evaluated for diagnosis; this cannot repair their training data. Results from different collision modes must be labeled separately. Before a formal comparison, all compared methods must use the same validated collision implementation. Do not loosen termination tolerances or discard real contacts to improve success rates.
