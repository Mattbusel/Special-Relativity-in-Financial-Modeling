# Special Relativity in Financial Modeling: Every price bar gets a Lorentz factor.

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

[![MIT license](https://img.shields.io/badge/license-MIT-00809A.svg)](LICENSE)

**Physics separated the ordinary from the extreme a century ago. *Markets can borrow the math.*** This library reads a market the way relativity reads motion. Every bar gets a speed, a Lorentz factor and a spacetime interval, computed from price, volume and momentum, and is labeled an ordinary move or a jump. A C++20 library, four command-line tools, ten sample tickers and the paper behind it.

| **7,977** | **4** | **10** | **15** |
|---|---|---|---|
| [lines of tests](https://github.com/Mattbusel/Special-Relativity-in-Financial-Modeling) | [command-line tools](https://github.com/Mattbusel/Special-Relativity-in-Financial-Modeling/blob/main/docs/REFERENCE.md) | [sample tickers with daily bars included](https://github.com/Mattbusel/Special-Relativity-in-Financial-Modeling) | [GitHub stars](https://github.com/Mattbusel/Special-Relativity-in-Financial-Modeling/stargazers) |

```text
https://gitlab.com/mattbusel/Special-Relativity-in-Financial-Modeling/-/releases/permalink/latest/downloads/srfm-windows-x64.zip
```

On Windows: unzip, double-click `demo.bat` · [Read the paper](Paper%201.1.pdf) · research code, not financial advice

**Already done.**

- **A C++20 core with four tools.** Regime validator and companions, built and tested with 7,977 lines of tests.
- **SPY as a worldline.** Ordinary moves and jumps drawn apart on real daily closes.
- **The theory is written down.** [Paper 1.1](Paper%201.1.pdf) sets out the model.

**Where this goes.**

- **A physics vocabulary for risk.** Built so jumps are a measured quantity, not an afterthought.
- **The foundation of a larger lab.** It already powers [SRFM Lab](https://mattbusel.github.io/srfm-lab/), where this math meets backtests and paper trading.

Project site: https://mattbusel.github.io/Special-Relativity-in-Financial-Modeling/

## Quick look

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.png">
  <img alt="SPY daily closes as a worldline: ordinary moves in solid teal, jumps in dashed red." src="assets/hero-light.png">
</picture>

## Install

[Download for Windows (.zip)](https://gitlab.com/mattbusel/Special-Relativity-in-Financial-Modeling/-/releases/permalink/latest/downloads/srfm-windows-x64.zip). Unzip, double-click `demo.bat`.

## Use

```text
regime_validator --input validation/data/SPY_1m.csv --output spy_regime.csv --ticker SPY
```

[Site](https://special-relativity-finance.vercel.app/) · [Full reference](docs/REFERENCE.md) · [Paper](Paper%201.1.pdf)

License: MIT, see [LICENSE](LICENSE).

More: [docs/DETAILS.md](docs/DETAILS.md)