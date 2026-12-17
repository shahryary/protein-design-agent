---
name: opendde
description: Prepare an OpenDDE prediction job and collect its structure files.
---

# OpenDDE

This optional adapter accepts a design table and target sequence. It prepares
JSON input for an external installation. The example workflows do not call it.

## Data handling

An external alignment service can receive input sequences if alignments are
missing. The adapter supplies per-chain alignment files and sets a local
service endpoint as a precaution. Check the installed tool’s networking
behavior before using confidential data. Model scores alone cannot establish
binding or selectivity.
