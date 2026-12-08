# IndexTTS-2.5 runtime source

This directory contains only UltraEval-Audio's isolated subprocess adapter.
The official runtime is not vendored into the repository.

The wrapper's `pre_command` clones and installs:

- Repository: `https://github.com/index-tts/index-tts.git`
- Tag: `v2.5.0`
- Commit: `39207d91c30899cad1e7c1b9eb678c241f678e55`

Model weights are downloaded from:

- `IndexTeam/IndexTTS-2.5`
