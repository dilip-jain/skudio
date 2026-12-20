# skudio

A visual development environment for scikit-learn. Build, tune and evaluate real `sklearn` pipelines through a browser UI, then export them as ordinary, readable Python code.

Not AutoML. Not a proprietary low-code abstraction. The generated code is idiomatic scikit-learn that runs standalone.

## Status

Alpha release. Version `0.3.0`.

## Install

```bash
pip install skudio
```

To launch the optional browser UI

```bash
pip install "skudio[ui]"
skudio
```

The core library supports graph contruction, validation, compilation, training, persistence, and scikit-learn code export without the UI extra.

## Project plan

- [Product and release roadmap](docs/ROADMAP.md)
- [Agent-ready implementation plan](docs/IMPLEMENTATION_PLAN.md)
- [Product and architecture decisions](docs/PRODUCT_ARCHITECTURE.md)