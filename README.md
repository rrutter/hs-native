# hs-native

Hand-written fast versions of hot functions of *Heavenly Sword*'s SPU jobs and audio mixer, used by
[heavenly-sword-recomp](https://github.com/rrutter/heavenly-sword-recomp) (it carries this repository
as the submodule `port/native`).

Each kernel replaces one loop or function of the game's own code and was checked against the
translated original it replaces (same output for every input seen in play, or bit for bit), and is
on by default. Nothing here is game code or translated game code: these are new implementations.

A fan project, not affiliated with Sony Interactive Entertainment or Ninja Theory. MIT licence, see
[LICENSE](LICENSE).
