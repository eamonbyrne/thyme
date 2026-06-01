This directory contains repository-level helper scripts.

- `setup_external_tools.sh`: clones and installs external tool checkouts under `external/`, defaults to the maintained `eamonbyrne` forks for LigandMPNN and MHCnuggets, and can isolate each tool in its own virtual environment.
- `package_manuscript_release.sh`: packages the local ignored `manuscript/` directory into release assets named `thyme-manuscript.pdf` and `thyme-manuscript-assets.zip`.
