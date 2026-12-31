# Security

netwatch often runs as root, handles process names and paths that any program can choose, and keeps a record of your network activity. So please report privately anything that lets someone:

- run code, as you or as root, through a process's name, path or connections
- get netwatch to load another user's model file while it runs as root
- send what it recorded off your machine
- stop it from raising alerts, or have traffic it flagged learned as normal without an `expected` label

[Report it here](https://github.com/Void1-1/netwatch/security/advisories/new) instead of in an issue. Only the latest version on `main` gets fixes.

A missed attack or a false alarm isn't a vulnerability, so an issue is the right place for those. The [privacy notes](README.md#privacy-notes) cover two known limits: loading a model file runs code from it, and a program running as you can change what you start with `sudo`.
