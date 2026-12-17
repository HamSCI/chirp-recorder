# chirp-recorder documentation index

> **Audience:** all
> **Status:** current
> **Verified against:** chirp-recorder 04fdf23 on 2026-11-21 — docs
> **Canonical for:** the map of this repo's docs

chirp-recorder is a client under development that replaces codar-sounder (not yet in a release) in the HamSCI sigmond suite. ★ = canonical; when two docs disagree the ★ one wins.
Suite-wide front door: [HamSCI/sigmond docs](https://github.com/HamSCI/sigmond/blob/main/docs/README.md); every component: [the suite's components](https://github.com/HamSCI/sigmond/blob/main/docs/COMPONENTS.md).

| Doc | Audience | What it gives you |
|-----|----------|-------------------|
| [../README.md](../README.md) ★ | all | what chirp-recorder is, install, configure, develop |
| [SWEEP-TIMING.md](SWEEP-TIMING.md) ★ | developers, data users | why every delay and offset counts from the sweep's onset |
| [DECHIRP.md](DECHIRP.md) ★ | operators, developers | how radiod can remove the sweep for us, and what such a channel cannot hear |
| [../tests/golden/README.md](../tests/golden/README.md) | developers | where the golden captures live, and what their labels hold |
